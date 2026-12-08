"""Validate the frozen primary comparison and export four individual vector PDFs.

Run from any directory; no GPU, model inference or clustering is used. Imports
perform no I/O, plotting, backend changes or imports of other generators.
The original combined PDF and source CSV are inputs, never outputs.
"""
from pathlib import Path
import csv
from decimal import Decimal
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[3]
AUTH = ROOT / "evidence_resolution/authoritative_v1"
MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
OUT = ROOT / "Paper/figures"
TAGS = ("tfidf", "biobert", "pubmedbert", "scibert", "minilm")
NAMES = ("TF-IDF", "BioBERT", "PubMedBERT", "SciBERT", "Sentence-MiniLM")
METHODS = ("KMeans", "HDBSCAN", "Hierarchical")
COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "D", "^")
SIZE = (3.55, 2.28)
BOUNDS = (.32, .12, .65, .84)
OFFSETS = (-.22, 0., .22)
# Only the fourth metric comes from the weighted reconciliation artifact.
PANELS = (
    ("silhouette", "fig02a_silhouette.pdf", "silhouette", .55, (.0, .1, .2, .3, .4, .5)),
    ("davies_bouldin", "fig02b_davies_bouldin.pdf", "davies_bouldin", 1.10, (.0, .2, .4, .6, .8, 1.0)),
    ("npmi_unweighted", "fig02c_npmi.pdf", "mean_npmi", .15, (.0, .03, .06, .09, .12, .15)),
    ("npmi_weighted", "fig02d_weighted_npmi.pdf", "document_weighted_npmi", .15, (.0, .03, .06, .09, .12, .15)),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def keyed(path, tag_field="tag"):
    rows = read_rows(path)
    result = {(r[tag_field], r["method"]): r for r in rows}
    assert len(result) == len(rows), f"Duplicate configuration in {path}"
    return result


def check_tables(points):
    """Check all relevant displayed cells without rewriting manuscript tables."""
    text = (ROOT / "Paper/main.tex").read_text(encoding="utf-8")
    def table(label):
        pos = text.index("\\label{" + label + "}")
        return text[pos:text.index("\\end{table*}", pos)]
    lookup = {(r["tag"], r["method"]): r for r in points}
    seen_core, seen_weighted = set(), set()
    current = None
    for line in table("tab:combined_metrics").splitlines():
        if "\\multirow" in line:
            current = TAGS[NAMES.index(re.findall(r"\{([^{}]+)\}", line)[-1])]
        if line.lstrip().startswith("&"):
            cells = [c.strip().replace("{,}", "").replace(",", "") for c in line.split("&")]
            key = (current, cells[1])
            r = lookup[key]
            assert int(cells[2]) == int(r["topics"])
            assert Decimal(cells[4]) == Decimal(r["coverage_pct"])
            for cell, field in zip(cells[5:8], ("silhouette", "davies_bouldin", "npmi_unweighted")):
                assert Decimal(cell) == Decimal(r[field]), (key, field)
            seen_core.add(key)
    for line in table("tab:weighted_npmi").splitlines():
        cells = [c.strip() for c in line.split("&")]
        if cells[0] in TAGS:
            key = (cells[0], cells[1])
            r = lookup[key]
            assert int(cells[2]) == int(r["topics"])
            assert Decimal(cells[3]) == Decimal(r["npmi_unweighted"])
            assert Decimal(cells[4]) == Decimal(r["npmi_weighted"])
            seen_weighted.add(key)
    assert seen_core == seen_weighted == set(lookup)


def evaluate():
    """Audit exact stored observations and independently rescore SAVED keywords."""
    import numpy as np
    import pandas as pd
    from nltk.corpus import stopwords
    from sklearn.feature_extraction.text import CountVectorizer

    core_path = AUTH / "metrics/authoritative_core_metrics.csv"
    weight_path = MET / "weighted_npmi_and_contamination_sensitivity.csv"
    frozen_path = MET / "figure02_source_data.csv"
    manifest_path = AUTH / "config/hash_manifest.csv"
    inputs = [core_path, weight_path, frozen_path, manifest_path,
              AUTH / "scripts/pinned_core_worker.py",
              MET.parent / "scripts/knowledge_mapping_checks.py",
              MET.parent / "scripts/npmi_convention_sensitivity.py"]
    manifest = {r["path"].replace("\\", "/"): r["sha256"] for r in read_rows(manifest_path)}
    def verified(path):
        assert sha(path) == manifest[path.relative_to(ROOT).as_posix()], path
        inputs.append(path)
        return path

    verified(core_path)
    core, weights, frozen = map(keyed, (core_path, weight_path, frozen_path))
    expected = {(tag, method) for tag in TAGS for method in METHODS}
    assert set(frozen) == set(weights) == expected
    assert {key for key in core if key[0] in TAGS} == expected
    raw = pd.read_csv(verified(AUTH / "kaggle_outputs/tfidf/pubmed_dataset.csv")).set_index("PMID")
    assert raw.index.is_unique
    stop = set(stopwords.words("english"))  # Installed resource only; never download.
    def clean(text):
        words = re.sub(r"[^a-zA-Z\s]", " ", text.lower()).split() if isinstance(text, str) else []
        return " ".join(w for w in words if w not in stop and len(w) > 2)
    docs = raw.Abstract.map(clean)
    docs = docs[docs.ne("")]
    assert len(docs) == 14064
    vectorizer = CountVectorizer(min_df=5, max_df=.95, binary=True, stop_words="english")
    binary = vectorizer.fit_transform(docs).tocsc()
    vocab = vectorizer.vocabulary_
    points, observations, topics, aggregates = [], [], [], []
    for tag, name in zip(TAGS, NAMES):
        base = AUTH / "kaggle_outputs" / tag
        assignments_path = verified(base / f"assignments_{tag}.csv")
        keywords_path = verified(base / f"topic_keywords_{tag}.csv")
        worker_by_method = {r["method"]: r for r in read_rows(verified(base / f"metrics_{tag}.csv"))}
        # Some worker representation labels are stale; verified directory/tag
        # identity, not that descriptive column, selects the primary run.
        assignments = pd.read_csv(assignments_path).set_index("PMID")
        assert assignments.index.is_unique
        pd.testing.assert_index_equal(assignments.index, docs.index)
        keywords = pd.DataFrame(read_rows(keywords_path)).astype({"cluster": int, "n_docs": int, "npmi": float})
        assert set(keywords.method) == set(METHODS)
        for mi, method in enumerate(METHODS):
            key = (tag, method)
            c, w, f = core[key], weights[key], frozen[key]
            labels = assignments[f"{method}_Cluster"]
            assert labels.notna().all()
            counts = labels[labels.ne(-1)].value_counts().sort_index()
            sub = keywords[keywords.method.eq(method)].set_index("cluster").sort_index()
            assert sub.index.is_unique
            assert np.array_equal(counts.index, sub.index)
            assert np.array_equal(counts.to_numpy(), sub.n_docs.to_numpy())
            assert sub.npmi.notna().all()  # Never zero-fill an undefined topic.
            assert len(sub) == int(c["n_topics"]) == int(w["n_topics"]) == int(f["topics"])
            retained = int(counts.sum())
            assert retained == int(c["core_docs"]) == int(w["n_docs"])
            assert len(labels) - retained == int(c["noise_docs"])
            assert round(100 * retained / len(labels), 2) == float(f["coverage_pct"])
            if method != "HDBSCAN":
                assert retained == 14064 and len(sub) == 5
            recomputed = []
            skipped_total = 0
            for cluster, topic in sub.iterrows():
                # Frozen descriptors verbatim: no local TF-IDF keyword extraction.
                words = [s.strip() for s in topic.top15_tfidf.split(",")][:10]
                ids = [vocab[word] for word in words if word in vocab]
                b = binary[:, ids]
                joint = (b.T @ b).toarray() / len(docs)
                freq = np.diag(joint)
                a, z = np.triu_indices(len(ids), 1)
                defined = joint[a, z] >= 1e-12
                skipped = int((~defined).sum())
                a, z = a[defined], z[defined]
                p = joint[a, z]
                scores = np.clip(np.log(p / (freq[a] * freq[z] + 1e-12)) / -np.log(p + 1e-12), -1, 1)
                assert len(scores) > 0
                score = float(scores.mean())
                assert abs(score - topic.npmi) < 1e-12, (key, cluster)
                recomputed.append(score)
                skipped_total += skipped
                topics.append(dict(tag=tag, method=method, cluster=int(cluster), n_docs=int(topic.n_docs),
                                   saved_keywords=topic.top15_tfidf, saved_npmi=topic.npmi,
                                   recomputed_npmi=score, absolute_error=abs(score-topic.npmi),
                                   defined_pairs=len(scores), undefined_pairs_excluded=skipped,
                                   keyword_source=keywords_path.relative_to(ROOT).as_posix()))
            mean = float(sub.npmi.mean())
            weighted = float(np.average(sub.npmi, weights=sub.n_docs))
            assert round(mean, 4) == float(c["mean_npmi"]) == float(w["unweighted_npmi"])
            assert round(weighted, 4) == float(w["document_weighted_npmi"])
            assert round(float(np.mean(recomputed)), 4) == float(c["mean_npmi"])
            assert round(float(np.average(recomputed, weights=sub.n_docs)), 4) == float(w["document_weighted_npmi"])
            aggregates.append(dict(tag=tag, method=method, n_topics=len(sub), retained_docs=retained,
                                   noise_docs=len(labels)-retained, weight_denominator=retained,
                                   unweighted_full_precision=mean, weighted_full_precision=weighted,
                                   undefined_pairs_excluded=skipped_total,
                                   mean_at_source_precision=c["mean_npmi"], weighted_at_source_precision=w["document_weighted_npmi"]))
            row = dict(f)
            assert row["representation"] == name
            points.append(row)
            for field, filename, source_field, _, _ in PANELS:
                source, source_path = (w, weight_path) if field == "npmi_weighted" else (c, core_path)
                token = source[source_field]
                assert Decimal(token) == Decimal(f[field]), (key, field)
                if field != "npmi_weighted":
                    assert Decimal(token) == Decimal(worker_by_method[method][source_field])
                observations.append(dict(panel=filename[5], tag=tag, method=method, metric=field,
                                         value=token, frozen_value=f[field], exact_decimal_equal=True,
                                         primary_source=source_path.relative_to(ROOT).as_posix(), primary_field=source_field,
                                         frozen_source=frozen_path.relative_to(ROOT).as_posix(),
                                         y_position=TAGS.index(tag)+OFFSETS[mi]))
    assert len(points) == 15 and len(observations) == 60 and len(topics) == 389
    check_tables(points)
    # Retain decimal tokens; never overwrite the original frozen CSV.
    with (MET / "figure02_panel_source_data.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    pd.DataFrame(observations).to_csv(MET / "figure02_validation.csv", index=False)
    pd.DataFrame(topics).to_csv(MET / "figure02_topic_validation.csv", index=False)
    pd.DataFrame(aggregates).to_csv(MET / "figure02_aggregation_validation.csv", index=False)
    import platform
    from importlib.metadata import version
    environment = dict(python=platform.python_version(),
                       packages={p: version(p) for p in ("numpy", "pandas", "matplotlib", "scikit-learn", "nltk", "PyMuPDF")},
                       cleaned_docs=len(docs), vocabulary_size=len(vocab),
                       english_stopwords_sha256=hashlib.sha256("\n".join(sorted(stop)).encode()).hexdigest(),
                       npmi_topic_tolerance=1e-12, aggregate_source_decimal_places=4,
                       plotting_policy="Exact stored primary values; full-precision topic aggregates retained separately")
    (MET / "figure02_environment.json").write_text(json.dumps(environment, indent=2)+"\n", encoding="utf-8")
    return points, inputs


def draw(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": .6,
             "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
             "ps.fonttype": 42, "pdf.use14corefonts": False}
    layout = []
    with plt.rc_context(style):
        for field, filename, _, upper, ticks in PANELS:
            fig = plt.figure(figsize=SIZE)
            ax = fig.add_axes(BOUNDS)
            for ri, tag in enumerate(TAGS):
                for mi, method in enumerate(METHODS):
                    row = next(r for r in points if (r["tag"], r["method"]) == (tag, method))
                    value = float(row[field])
                    assert 0 < value < upper
                    ax.plot(value, ri+OFFSETS[mi], marker=MARKERS[mi], color=COLORS[mi],
                            linestyle="none", markersize=4.5, markeredgewidth=.4,
                            markeredgecolor="white", zorder=3)
            ax.set(yticks=range(5), yticklabels=NAMES, ylim=(4.55, -.55), xlim=(0, upper), xticks=ticks)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.tick_params(axis="y", length=0, pad=4)
            ax.tick_params(axis="x", direction="out", length=2.5, width=.6, pad=3)
            ax.spines[["top", "right"]].set_visible(False)
            # LaTeX names metrics/directions; no Python captions, legends or grids.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                box = label.get_window_extent(renderer)
                assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
            assert len(ax.lines) == 15 and not fig.legends and ax.get_title() == ""
            fig.savefig(OUT / filename, bbox_inches=None,
                        metadata={"Creator": "generate_figure02.py", "CreationDate": None, "ModDate": None})
            layout.append(dict(file=filename, size_inches=SIZE, axes_fraction=BOUNDS,
                               y_limits=[4.55, -.55], row_centers=list(range(5)), algorithm_offsets=OFFSETS,
                               x_limits=[0, upper], x_ticks=ticks, tick_format="%.2f", font="DejaVu Sans",
                               tick_font_pt=7, marker_size_pt=4.5, point_count=15))
            plt.close(fig)
    (MET / "figure02_layout.json").write_text(json.dumps(layout, indent=2)+"\n", encoding="utf-8")


def inspect_pdfs(points):
    import pymupdf
    records, positions = [], []
    for field, filename, _, upper, _ in PANELS:
        with pymupdf.open(OUT / filename) as doc:
            assert len(doc) == 1
            page = doc[0]
            assert not page.get_images(full=True)
            paths = page.get_drawings()
            assert len(paths) >= 15
            colored = []
            for mi, color in enumerate(COLORS):
                rgb = tuple(int(color[i:i+2], 16)/255 for i in (1, 3, 5))
                marks = [p for p in paths if p["fill"] and max(abs(a-b) for a,b in zip(p["fill"], rgb)) < 1e-6]
                assert len(marks) == 5
                colored.extend(marks)
                for ri, (tag, mark) in enumerate(zip(TAGS, sorted(marks, key=lambda p:p["rect"].y0))):
                    row = next(r for r in points if (r["tag"], r["method"]) == (tag, METHODS[mi]))
                    x = SIZE[0]*72*(BOUNDS[0]+BOUNDS[2]*float(row[field])/upper)
                    y = SIZE[1]*72*(1-BOUNDS[1]-BOUNDS[3]+BOUNDS[3]*(ri+OFFSETS[mi]+.55)/5.10)
                    rect = mark["rect"]
                    actual_x, actual_y = (rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2
                    assert abs(actual_x-x) < .001 and abs(actual_y-y) < .001
                    positions.append(dict(file=filename, tag=tag, method=METHODS[mi], value=row[field],
                                          expected_x_pt=x, actual_x_pt=actual_x,
                                          expected_y_pt=y, actual_y_pt=actual_y))
            assert len(colored) == 15
            fonts = []
            for font in page.get_fonts(full=True):
                name, ext, kind, content = doc.extract_font(font[0])
                assert content and ext in ("ttf", "cff", "otf"), (filename, font)
                fonts.append(dict(name=name, type=kind, embedded_bytes=len(content)))
            assert fonts
            records.append(dict(file=filename, width_pt=page.rect.width, height_pt=page.rect.height,
                                drawing_paths=len(paths), raster_images=0, embedded_fonts=fonts))
    (MET / "figure02_pdf_validation.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
    with (MET / "figure02_pdf_positions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(positions[0]))
        writer.writeheader()
        writer.writerows(positions)


def main():
    points, inputs = evaluate()
    draw(points)
    inspect_pdfs(points)
    outputs = [MET / name for name in (
        "figure02_panel_source_data.csv", "figure02_validation.csv", "figure02_topic_validation.csv",
        "figure02_aggregation_validation.csv", "figure02_layout.json", "figure02_pdf_validation.json",
        "figure02_pdf_positions.csv", "figure02_environment.json")]
    files = [*inputs, Path(__file__).resolve(), *outputs, *[OUT / p[1] for p in PANELS]]
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    (MET / "figure02_hashes.json").write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf-8")
    print("Verified 60/60 metric observations, 389 topic scores, 15 assignment partitions and both manuscript tables.")
    print("Exported four independent vector PDFs with embedded fonts; original artifacts unchanged.")


if __name__ == "__main__":
    main()
