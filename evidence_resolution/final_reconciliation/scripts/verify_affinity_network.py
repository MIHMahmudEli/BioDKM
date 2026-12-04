"""Audit import safety, preservation and final manuscript placement of the networks."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/"evidence_resolution/final_reconciliation"
MET = BASE/"metrics"
ARCHIVE = BASE/"archive/affinity_network_before_five_representations"
PROOFS = BASE/"inspection/affinity_network"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_audit():
    sys.dont_write_bytecode = True
    armed,attempts = [True],[]
    def snapshot():
        return {str(p):(p.stat().st_size,p.stat().st_mtime_ns) for folder in
                (ROOT/"Paper/figures",MET,BASE/"figures") for p in folder.rglob("*") if p.is_file()}
    before = snapshot()
    def audit(event,args):
        if not armed[0]:
            return
        write = event=="open" and ((isinstance(args[1],str) and any(c in args[1] for c in "wax+")) or
                                   (isinstance(args[2],int) and args[2] & (1|2|64|512|1024)))
        if write or event in ("os.mkdir","os.remove","os.rename","os.rmdir","subprocess.Popen","os.system","os.utime","os.chmod"):
            attempts.append(event)
            raise AssertionError(f"Import side effect: {event}")
    sys.addaudithook(audit)
    spec = importlib.util.spec_from_file_location("affinity_import_probe",BASE/"figures/generate_figure19.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    armed[0] = False
    assert before==snapshot() and not attempts and callable(module.main)
    assert not any(n.startswith(("matplotlib","networkx","generate_figure")) for n in sys.modules)
    return dict(attempted_mutations=attempts,tracked_files=len(before),outputs_unchanged=True,
                plotting_libraries_imported=False,other_generators_imported=False,explicit_main=True)


def figure_labels(text):
    return {m[1]:(int(m[2]),int(m[3])) for m in re.finditer(r"\\newlabel\{(fig:[^}]+)\}\{\{(\d+)\}\{(\d+)\}",text)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render",action="store_true")
    args = parser.parse_args()
    result = {"import_safety":import_audit()}
    originals = json.loads((ARCHIVE/"preservation_hashes.json").read_text())
    assert all(sha(ROOT/p)==h for p,h in originals.items())
    archives = json.loads((ARCHIVE/"archive_hashes.json").read_text())
    assert all(sha(ARCHIVE/p)==h for p,h in archives.items())
    generated = json.loads((MET/"figure19_hashes.json").read_text())
    assert all(sha(ROOT/p)==h for p,h in generated.items())
    result["preservation"] = dict(existing_figures_and_metrics_unchanged=len(originals),
                                   existing_figures=sum(p.startswith("Paper/figures/") for p in originals),
                                   archived_files=len(archives),generation_hashes_verified=len(generated))
    old = (ARCHIVE/"Paper/main.tex").read_text(encoding="utf-8")
    new = (ROOT/"Paper/main.tex").read_text(encoding="utf-8")
    pattern = r"% BEGIN AFFINITY_NETWORK_ADDITION.*?% END AFFINITY_NETWORK_ADDITION\n\n"
    stripped,n = re.subn(pattern,"",new,flags=re.S)
    old_stripped,old_n = re.subn(pattern,"",old,flags=re.S)
    assert n==old_n==1 and stripped==old_stripped
    result["manuscript_scope"] = "Only the existing Section 4.3 network paragraph/figure changed; Abstract, Methodology and all unrelated text unchanged"
    old_labels = figure_labels((ARCHIVE/"Paper/main.aux").read_text())
    labels = figure_labels((ROOT/"Paper/main.aux").read_text())
    assert set(labels)==set(old_labels)
    for label,(number,_) in old_labels.items():
        assert labels[label][0] == number
    result["figure_numbers_and_pages"] = labels
    network_number,network_page = labels["fig:retrieval_affinity_networks"]
    assert network_number==10 and labels["fig:comorbidity_heatmap"][1]<labels["fig:bridge_occupancy"][1]<network_page
    import pymupdf
    with pymupdf.open(ROOT/"Paper/main.pdf") as doc:
        result["manuscript_pages"] = len(doc)
        page = doc[network_page-1]
        panels = [p["rect"] for p in page.get_drawings() if p["fill"]==(1.,1.,1.)
                  and 150<p["rect"].width<160 and abs(p["rect"].width-p["rect"].height)<.01]
        panels.sort(key=lambda r:(round(r.y0,2),r.x0))
        assert len(panels)==5
        assert max(r.y0 for r in panels[:3])-min(r.y0 for r in panels[:3])<.01
        assert abs(panels[3].y0-panels[4].y0)<.01
        assert abs(panels[0].x0-panels[3].x0)<.01 and abs(panels[1].x0-panels[4].x0)<.01
        assert max(r.width for r in panels)-min(r.width for r in panels)<.01
        spans = [s for b in page.get_text("dict")["blocks"] if "lines" in b for l in b["lines"] for s in l["spans"]]
        nodes = [s for s in spans if s["font"]=="DejaVuSans"]
        assert len(nodes)==40
        for code in ("DM","CA","CV","NE","ST","HT","AD","PD"):
            matches = [n for n in nodes if n["text"]==code]
            assert len(matches)==5
            relative = []
            for panel in panels:
                match, = [s for s in matches if panel.contains(pymupdf.Rect(s["bbox"]))]
                relative.append((match["bbox"][0]-panel.x0,match["bbox"][1]-panel.y0))
            assert max(p[0] for p in relative)-min(p[0] for p in relative)<.01
            assert max(p[1] for p in relative)-min(p[1] for p in relative)<.01
        for i,node in enumerate(nodes):
            assert not any(pymupdf.Rect(node["bbox"]).intersects(pymupdf.Rect(other["bbox"])) for other in nodes[i+1:])
        result["publication_geometry"] = dict(panel_rectangles=[tuple(p) for p in panels],
                                              width_mm=panels[0].width*25.4/72,height_mm=panels[0].height*25.4/72,
                                              label_font_pt=nodes[0]["size"],aligned=True,node_label_overlaps=0)
        scale = panels[0].width/158.4
        # Shared legend sample strokes: verify widths after LaTeX scales the panels.
        legend = [p for p in page.get_drawings() if p["rect"].y1<panels[0].y0 and p["type"]=="s"
                  and abs(p["rect"].height)<.01 and 15<p["rect"].width<17]
        assert len(legend)==5
        assert all(abs(a-b)<.001 for a,b in zip(sorted(p["width"] for p in legend),
                                                sorted(scale*6*r for r in (.3,.3,.1,.5,1.0))))
        result["shared_legend_widths_verified"] = True
        if args.render:
            PROOFS.mkdir(parents=True,exist_ok=True)
            for label in ("fig:comorbidity_heatmap","fig:bridge_occupancy","fig:retrieval_affinity_networks"):
                number,pg = labels[label]
                for dpi in (72,144):
                    doc[pg-1].get_pixmap(dpi=dpi).save(PROOFS/f"final_figure{number:02}_{dpi}dpi.png")
    compilation = {}
    for pass_number in (1,2):
        text = (BASE/f"logs/figure19_compile_pass{pass_number}.log").read_text(errors="replace")
        assert "Output written on main.pdf" in text and "Fatal error" not in text
        if pass_number==2:
            assert not any(s in text for s in ("undefined references","Label(s) may have changed","Rerun to get cross-references"))
        compilation[pass_number] = dict(overfull_boxes=text.count("Overfull"),underfull_boxes=text.count("Underfull"),
                                        latex_warnings=re.findall(r"LaTeX Warning: ([^\n]+)",text))
    result["compilation"] = compilation
    result["temporary_inspection_files_present"] = PROOFS.exists()
    if not args.render:
        assert not PROOFS.exists()
    (MET/"figure19_final_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    report = ROOT/"AFFINITY_NETWORK_REVISION_REPORT.md"
    if not args.render and report.exists():
        files = [*[ROOT/p for p in generated],MET/"figure19_hashes.json",MET/"figure19_final_verification.json",
                 Path(__file__).resolve(),report,ROOT/"Paper/main.tex",ROOT/"Paper/main.pdf",
                 *[p for p in ARCHIVE.rglob("*") if p.is_file()],*BASE.glob("logs/figure19_compile_pass*.log"),
                 *[ROOT/p for p in ("FIGURE_08_REVISION_REPORT.md","KNOWLEDGE_MAPPING_REVISION_REPORT.md","FIGURE_02_FINAL_STANDARDIZATION_REPORT.md")]]
        (MET/"figure19_final_hashes.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
