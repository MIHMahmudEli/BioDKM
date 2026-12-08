"""Verify PMID-derived category affinities and export five vector networks.

Import-safe: only standard-library definitions at module scope. No old plotting
script is imported; no model, clustering fit or new experiment is executed.
Figure file IDs remain fig19; the manuscript assigns the display number.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[3]
AUTH = ROOT / "evidence_resolution/authoritative_v1"
BASE = ROOT / "evidence_resolution/final_reconciliation"
MET = BASE / "metrics"
DEP = ROOT / "evidence_resolution/dependent_v1/metrics"
OUT = ROOT / "Paper/figures"
TAGS = ("tfidf", "biobert", "minilm", "pubmedbert", "scibert")
TOPICS = (132, 88, 113, 3, 3)
FILES = ("fig19a_tfidf_affinity_network.pdf", "fig19b_biobert_affinity_network.pdf",
         "fig19c_minilm_affinity_network.pdf", "fig19d_pubmedbert_affinity_network.pdf",
         "fig19e_scibert_affinity_network.pdf")
CODES = ("DM", "CA", "CV", "NE", "ST", "HT", "AD", "PD")
NODE_COLORS = ("#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#D55E00", "#0072B2", "#999999")
POSITIVE, NEGATIVE = "#0072B2", "#D55E00"
SIZE = (2.2, 2.2)
AXES = (.02, .02, .96, .96)
LIMIT = 1.20
NODE_SIZE = 260
WIDTH_PER_R = 6.0  # points per unit |r|, no floor or representation-specific normalization


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def evaluate():
    import numpy as np
    import pandas as pd
    from nltk.corpus import stopwords

    inputs = [ROOT/"notebooks/API.ipynb", AUTH/"config/hash_manifest.csv",
              MET/"figure08_affinities.csv", MET/"figure08_occupancy.csv",
              ROOT/"evidence_resolution/dependent_v1/scripts/recompute_alignment_mesh_network.py"]
    manifest = {r["path"].replace("\\", "/"):r["sha256"] for r in rows(inputs[1])}
    def verified(path):
        assert sha(path) == manifest[path.relative_to(ROOT).as_posix()], path
        inputs.append(path)
        return path

    notebook = json.loads(inputs[0].read_text(encoding="utf-8"))
    output = "\n".join("".join(o.get("text", [])) for c in notebook["cells"] for o in c.get("outputs", []))
    categories = re.findall(r"^Collecting for: (.+)$", output, re.M)
    assert len(categories) == len(set(categories)) == 8
    category_counts = [int(re.search(r"^"+re.escape(c)+r"\s+(\d+)$", output, re.M)[1]) for c in categories]
    raw = pd.read_csv(verified(AUTH/"kaggle_outputs/tfidf/pubmed_dataset.csv"))
    assert len(raw) == sum(category_counts) == 14065 and raw.PMID.is_unique
    boundaries = np.cumsum(category_counts)[:-1]-1
    assert (np.diff(raw.PMID)[boundaries] > 0).all()
    stop = set(stopwords.words("english"))
    def nonempty(text):
        words = re.sub(r"[^a-zA-Z\s]", " ", text.lower()).split() if isinstance(text, str) else []
        return any(w not in stop and len(w)>2 for w in words)
    keep = raw.Abstract.map(nonempty)
    provenance = pd.DataFrame(dict(PMID=raw.PMID, raw_row=np.arange(len(raw)),
                                   category=np.repeat(categories, category_counts), retained=keep))
    labels = provenance.loc[keep].set_index("PMID").category
    assert len(labels) == 14064 and labels.index.is_unique
    nodes = [dict(query_order=i+1, node=code, category=category, color=color,
                  x=math.sin(i*math.pi/4), y=math.cos(i*math.pi/4), node_size_pt2=NODE_SIZE,
                  label_color="white" if code == "AD" else "#111111",
                  raw_documents=category_counts[i], cleaned_documents=int(labels.eq(category).sum()))
             for i,(code,category,color) in enumerate(zip(CODES,categories,NODE_COLORS))]
    affinity_rows = rows(MET/"figure08_affinities.csv")
    affinities = {(r["representation"],r["row"],r["column"]):r for r in affinity_rows}
    assert len(affinities) == len(affinity_rows) == 320
    saved_occupancy = pd.read_csv(MET/"figure08_occupancy.csv")
    assert len(saved_occupancy) == 2712 and not saved_occupancy.duplicated(["representation","cluster","category"]).any()
    core_metrics = pd.read_csv(verified(AUTH/"metrics/authoritative_core_metrics.csv"))
    for tag in ("pubmedbert", "scibert"):
        assert core_metrics.query("tag == @tag and method == 'HDBSCAN'").n_topics.iloc[0] == 3
        assert {int(r["n_topics"]) for r in affinity_rows if r["representation"] == tag} == {3}

    edges, audits, occupancy, summaries = [], [], [], []
    for tag, n_topics in zip(TAGS, TOPICS):
        base = AUTH/"kaggle_outputs"/tag
        assignment_file = verified(base/f"assignments_{tag}.csv")
        assignments = pd.read_csv(assignment_file).set_index("PMID")
        assert assignments.index.is_unique
        pd.testing.assert_index_equal(assignments.index, labels.index)
        groups = assignments.HDBSCAN_Cluster
        assert groups.notna().all()
        retained = groups[groups.ne(-1)]
        counts = pd.crosstab(retained, labels.loc[retained.index]).reindex(columns=categories, fill_value=0)
        sizes = counts.sum(axis=1)
        expected = core_metrics.query("tag == @tag and method == 'HDBSCAN'").iloc[0]
        assert len(counts) == n_topics == expected.n_topics
        assert sizes.sum() == len(retained) == expected.core_docs
        assert len(groups)-len(retained) == expected.noise_docs
        topic_file = verified(base/f"topic_keywords_{tag}.csv")
        topic_sizes = pd.read_csv(topic_file).query("method == 'HDBSCAN'").set_index("cluster").n_docs.sort_index()
        pd.testing.assert_series_equal(topic_sizes, sizes, check_names=False)
        proportions = counts.div(sizes, axis=0)
        np.testing.assert_allclose(proportions.sum(axis=1), 1, atol=1e-15, rtol=0)
        saved = saved_occupancy.query("representation == @tag").set_index(["cluster","category"])
        assert len(saved) == n_topics*8
        for cluster in counts.index:
            for category in categories:
                s = saved.loc[(cluster,category)]
                assert s["count"] == counts.loc[cluster,category] and s.n_docs == sizes.loc[cluster]
                value = proportions.loc[cluster,category]
                assert abs(value-s.proportion) < 1e-15
                occupancy.append(dict(representation=tag,cluster=cluster,category=category,
                                      count=int(counts.loc[cluster,category]),n_docs=int(sizes.loc[cluster]),
                                      proportion=value,saved_proportion=s.proportion))
        # Independent Pearson calculation: centered dot products, equal topic weight.
        x = proportions.to_numpy()
        centered = x-x.mean(axis=0)
        norms = np.sqrt((centered**2).sum(axis=0))
        assert (norms > 0).all()
        corr = (centered.T@centered)/np.outer(norms,norms)
        stored_x = saved.proportion.unstack().loc[counts.index,categories].to_numpy()
        corr_from_saved = np.corrcoef(stored_x, rowvar=False)
        disease_path = DEP/f"disease_affinity_{tag}.csv"
        inputs.append(disease_path)
        disease = pd.read_csv(disease_path, index_col=0)
        assert disease.columns.tolist() == disease.index.tolist() == categories
        assert np.isfinite(corr).all()
        np.testing.assert_allclose(corr, corr.T, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.diag(corr), 1, atol=1e-14, rtol=0)
        for i, first in enumerate(categories):
            for j, second in enumerate(categories):
                f = affinities[tag,first,second]
                assert int(f["n_topics"]) == n_topics
                for reference in (float(f["r"]),float(f["reference"]),disease.loc[first,second],corr_from_saved[i,j]):
                    assert abs(corr[i,j]-reference) < 1e-12, (tag, first, second)
                if i >= j:
                    continue
                token = f["r"]  # Preserve the Figure 8 decimal string verbatim.
                weight = float(token)
                assert weight != 0 and abs(weight) <= 1
                edge = dict(representation=tag,source=CODES[i],target=CODES[j],
                            source_category=first,target_category=second,r=token,n_topics=n_topics,
                            sign="positive" if weight>0 else "negative",abs_r=abs(weight),
                            width_pt=WIDTH_PER_R*abs(weight),displayed=True)
                edges.append(edge)
                audits.append(dict(representation=tag,source=CODES[i],target=CODES[j],
                                   r_plotted=token,r_from_assignments=corr[i,j],
                                   r_from_figure08_occupancy=corr_from_saved[i,j],
                                   r_disease_affinity=disease.loc[first,second],
                                   r_figure08_reference=f["reference"],
                                   r_reverse=affinities[tag,second,first]["r"],
                                   max_absolute_error=max(abs(weight-v) for v in (corr[i,j],corr_from_saved[i,j],disease.loc[first,second])),
                                   included=True,selection_rule="all unique off-diagonal pairs; no threshold",
                                   assignment_source=assignment_file.relative_to(ROOT).as_posix()))
        selected = [e for e in edges if e["representation"] == tag]
        assert len(selected) == len({(e["source"],e["target"]) for e in selected}) == 28
        assert all(e["source"] != e["target"] for e in selected)
        summaries.append(dict(representation=tag,n_topics=n_topics,retained_documents=len(retained),
                              noise_documents=len(groups)-len(retained),nodes=8,edges=28,omitted_edges=0,
                              comparison_group="low_cardinality_diagnostic" if n_topics==3 else "higher_cardinality",
                              largest_topic_documents=int(sizes.max()),
                              largest_topic_share_of_retained=float(sizes.max()/sizes.sum()),
                              positive_edges=sum(e["sign"]=="positive" for e in selected),
                              negative_edges=sum(e["sign"]=="negative" for e in selected),
                              min_r=min(float(e["r"]) for e in selected),max_r=max(float(e["r"]) for e in selected),
                              min_absolute_r=min(e["abs_r"] for e in selected)))
        write_rows(MET/f"figure19_edges_{tag}.csv",selected)
    assert len(edges) == 140 and len(occupancy) == 2712
    write_rows(MET/"figure19_nodes.csv",nodes)
    write_rows(MET/"figure19_edges.csv",edges)
    write_rows(MET/"figure19_edge_validation.csv",audits)
    write_rows(MET/"figure19_occupancy_validation.csv",occupancy)
    write_rows(MET/"figure19_summary.csv",summaries)
    provenance.to_csv(MET/"figure19_pmid_provenance.csv",index=False)
    return nodes,edges,inputs


def draw(nodes, edges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    from importlib.metadata import version
    import platform

    pos = {n["node"]:(n["x"],n["y"]) for n in nodes}
    style = {"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
             "pdf.use14corefonts":False,"lines.scale_dashes":False}
    with plt.rc_context(style):
        for tag, filename in zip(TAGS, FILES):
            graph = nx.Graph()
            graph.add_nodes_from(CODES)
            for edge in edges:
                if edge["representation"] == tag:
                    graph.add_edge(edge["source"],edge["target"],weight=float(edge["r"]))
            assert not graph.is_directed() and graph.number_of_edges() == 28
            assert nx.number_of_selfloops(graph) == 0
            fig = plt.figure(figsize=SIZE)
            ax = fig.add_axes(AXES)
            # All pairs in fixed category order; neither sign nor weight determines z-order.
            for first,second in graph.edges():
                weight = graph[first][second]["weight"]
                nx.draw_networkx_edges(graph,pos,edgelist=[(first,second)],ax=ax,arrows=False,
                                       width=WIDTH_PER_R*abs(weight),edge_color=POSITIVE if weight>0 else NEGATIVE,
                                       style="solid" if weight>0 else (0,(3,2)),alpha=1)
            nx.draw_networkx_nodes(graph,pos,nodelist=list(CODES),node_color=list(NODE_COLORS),
                                   node_size=NODE_SIZE,edgecolors="#333333",linewidths=.55,ax=ax)
            for node in nodes:
                ax.text(node["x"],node["y"],node["node"],ha="center",va="center",fontsize=8,
                        color=node["label_color"],zorder=4)
            ax.set(xlim=(-LIMIT,LIMIT),ylim=(-LIMIT,LIMIT),aspect="equal")
            ax.set_axis_off()
            fig.canvas.draw()
            boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in ax.texts]
            assert not any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:])
            assert all(b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.x1 and b.y1<=fig.bbox.y1 for b in boxes)
            fig.savefig(OUT/filename,bbox_inches=None,
                        metadata={"Creator":"generate_figure19.py","CreationDate":None,"ModDate":None})
            plt.close(fig)
    metadata = dict(size_inches=SIZE,axes_fraction=AXES,axis_limits=[-LIMIT,LIMIT],
                    node_size_pt2=NODE_SIZE,node_font_pt=8,node_order=CODES,
                    position_rule="collection order, clockwise from top; unit circle",
                    width_rule="6 * abs(r) points in source PDF; no minimum width; common to all panels",
                    edge_selection="all 28 unique pairs per representation; no sparsification or threshold",
                    negative_dash_pt=[3,2],positive_color=POSITIVE,negative_color=NEGATIVE,
                    edge_zorder="fixed query-pair order, independent of weight/sign",
                    excluded_representations=[],
                    higher_cardinality_representations={"tfidf":132,"biobert":88,"minilm":113},
                    low_cardinality_diagnostics={"pubmedbert":3,"scibert":3},
                    diagnostic_caveat="Near-unit correlations from three highly imbalanced compositional topics need not indicate strong biomedical relationships",
                    python=platform.python_version(),packages={p:version(p) for p in ("numpy","pandas","networkx","matplotlib","nltk","PyMuPDF")})
    (MET/"figure19_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")


def inspect_pdfs(nodes,edges):
    import pymupdf
    checks,edge_checks,node_checks = [],[],[]
    for tag, filename in zip(TAGS,FILES):
        with pymupdf.open(OUT/filename) as doc:
            assert len(doc)==1 and not doc[0].get_images(full=True)
            page = doc[0]
            assert set(page.get_text().split()) == set(CODES)
            fonts = [dict(name=doc.extract_font(f[0])[0],embedded_bytes=len(doc.extract_font(f[0])[3]))
                     for f in page.get_fonts(full=True)]
            assert fonts and all(f["embedded_bytes"]>0 for f in fonts)
            paths = page.get_drawings()
            edge_paths = [p for p in paths if p["type"]=="s" and len(p["items"])==1 and p["items"][0][0]=="l"]
            assert len(edge_paths)==28
            widths = sorted(p["width"] for p in edge_paths)
            expected = sorted(e["width_pt"] for e in edges if e["representation"]==tag)
            assert all(abs(a-b)<1e-5 for a,b in zip(widths,expected))
            negative = [p for p in edge_paths if p["dashes"] != "[] 0"]
            assert len(negative)==sum(e["sign"]=="negative" for e in edges if e["representation"]==tag)
            def mapped(x,y):
                return (SIZE[0]*72*(AXES[0]+AXES[2]*(x+LIMIT)/(2*LIMIT)),
                        SIZE[1]*72*(1-AXES[1]-AXES[3]*(y+LIMIT)/(2*LIMIT)))
            coordinates = {n["node"]:mapped(n["x"],n["y"]) for n in nodes}
            lookup = {(e["source"],e["target"]):e for e in edges if e["representation"]==tag}
            seen = set()
            for path in edge_paths:
                first,second = path["items"][0][1:]
                names = [min(coordinates,key=lambda code:math.dist(point,coordinates[code])) for point in (first,second)]
                assert all(math.dist(point,coordinates[code])<1e-3 for point,code in zip((first,second),names))
                pair = tuple(sorted(names,key=CODES.index))
                assert pair not in seen and pair in lookup
                seen.add(pair)
                edge = lookup[pair]
                color = POSITIVE if edge["sign"]=="positive" else NEGATIVE
                rgb = tuple(int(color[i:i+2],16)/255 for i in (1,3,5))
                assert max(abs(a-b) for a,b in zip(path["color"],rgb))<1e-6
                assert (path["dashes"]=="[] 0") == (edge["sign"]=="positive")
                assert abs(path["width"]-edge["width_pt"])<1e-5
                edge_checks.append(dict(file=filename,source=pair[0],target=pair[1],r=edge["r"],
                                        expected_width_pt=edge["width_pt"],actual_width_pt=path["width"],
                                        color_verified=True,dashes=path["dashes"],endpoints_verified=True))
            assert len(seen)==28
            for node in nodes:
                rgb = tuple(int(node["color"][i:i+2],16)/255 for i in (1,3,5))
                # MuPDF's DeviceGray-to-RGB conversion differs by <1e-4 for gray.
                matches = [p for p in paths if p["fill"] and max(abs(a-b) for a,b in zip(p["fill"],rgb))<1e-4]
                assert len(matches)==1
                rect = matches[0]["rect"]
                center = ((rect.x0+rect.x1)/2,(rect.y0+rect.y1)/2)
                assert math.dist(center,coordinates[node["node"]])<1e-3
                assert abs(rect.width-math.sqrt(NODE_SIZE))<1e-3 and abs(rect.height-rect.width)<1e-3
                node_checks.append(dict(file=filename,node=node["node"],x_pt=center[0],y_pt=center[1],
                                        diameter_pt=rect.width,color=node["color"]))
            checks.append(dict(file=filename,width_pt=page.rect.width,height_pt=page.rect.height,
                               vector_paths=len(paths),edge_paths=28,dashed_edges=len(negative),
                               raster_images=0,embedded_fonts=fonts,min_width_pt=min(widths),max_width_pt=max(widths)))
    (MET/"figure19_pdf_validation.json").write_text(json.dumps(checks,indent=2)+"\n")
    write_rows(MET/"figure19_pdf_edge_validation.csv",edge_checks)
    write_rows(MET/"figure19_pdf_node_validation.csv",node_checks)


def main():
    nodes,edges,inputs = evaluate()
    draw(nodes,edges)
    inspect_pdfs(nodes,edges)
    files = [*inputs,Path(__file__).resolve(),*[OUT/f for f in FILES],
             *[p for p in MET.glob("figure19_*") if p.suffix in (".csv",".json") and "hashes" not in p.name and "final" not in p.name]]
    (MET/"figure19_hashes.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2)+"\n")
    print("Verified 140 undirected signed edges, 2712 occupancy cells, and 339 topic sizes against PMID-keyed assignments.")
    print("Exported five independent vector PDFs; all 28 pairs per network included on one absolute width scale.")


if __name__ == "__main__":
    main()
