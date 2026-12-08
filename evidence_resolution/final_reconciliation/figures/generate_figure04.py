"""Export the fifteen independent Figure 4 PDFs; run from any directory."""
import colorsys
import hashlib
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from nltk.corpus import stopwords
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
AUTH = ROOT / "evidence_resolution/authoritative_v1"
OUTPUT = ROOT / "Paper/figures"
TAGS = ("tfidf", "biobert", "pubmedbert", "scibert", "minilm")
METHODS = {"kmeans": "KMeans", "hdbscan": "HDBSCAN", "ward": "Hierarchical"}
MANIFEST = pd.read_csv(AUTH / "config/hash_manifest.csv").set_index("path")
MANIFEST.index = MANIFEST.index.str.replace("\\", "/", regex=False)
NOISE = "#c7c7c7"


def verified(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == MANIFEST.loc[path.relative_to(ROOT).as_posix(), "sha256"], path
    return path


def cleaned_pmids():
    path = AUTH / "kaggle_outputs/tfidf/pubmed_dataset.csv"
    raw = pd.read_csv(verified(path))
    stop = set(stopwords.words("english"))
    # The five primary workers all use the "space" cleaning protocol.
    def retained(text):
        if not isinstance(text, str):
            return False
        words = re.sub(r"[^a-zA-Z\s]", " ", text.lower()).split()
        return any(len(word) > 2 and word not in stop for word in words)

    ids = pd.Index(raw.loc[raw.Abstract.map(retained), "PMID"])
    assert raw.PMID.is_unique and ids.is_unique and len(ids) == 14064
    return ids


def plot_panel(frame, column, seed, path, limits):
    labels = frame[column].to_numpy()
    clusters = np.unique(labels[labels != -1])
    # Permute independently per panel: color is a nominal, local encoding.
    palette = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#aa4422"]
    if len(clusters) > len(palette):
        palette = [colorsys.hls_to_rgb(i / len(clusters), [0.36, 0.51, 0.43][i % 3],
                                      [0.72, 0.85][i % 2]) for i in range(len(clusters))]
    order = np.random.default_rng(seed).permutation(len(palette))
    colors = {cluster: palette[i] for cluster, i in zip(clusters, order)}
    fig = plt.figure(figsize=(2.18, 1.48))
    ax = fig.add_axes([0.14, 0.15, 0.84, 0.83])
    ax.scatter(frame.UMAP1, frame.UMAP2, c=[colors.get(c, NOISE) for c in labels],
               s=1.0, linewidths=0, rasterized=False)
    ax.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(length=2, width=0.5, pad=1.8)
    fig.savefig(path)
    plt.close(fig)


def main(mappings_only=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "pdf.fonttype": 42, "axes.linewidth": 0.5})
    pmids = cleaned_pmids()
    for row, tag in enumerate(TAGS):
        folder = AUTH / "kaggle_outputs" / tag
        def load(kind):
            return pd.read_csv(verified(folder / f"{kind}_{tag}.csv"))

        coords = load("umap")
        assignments = load("assignments").set_index("PMID")
        metrics = load("metrics").set_index("method")
        assert list(coords) == ["UMAP1", "UMAP2"] and np.isfinite(coords).all().all()
        pd.testing.assert_index_equal(assignments.index, pmids)
        coords.index = pmids
        frame = coords.join(assignments, validate="one_to_one")
        assert frame.index.equals(pmids) and frame.notna().all().all()
        if mappings_only:
            destination = ROOT / "evidence_resolution/final_reconciliation/metrics"
            coords.to_csv(destination / f"figure04_pmid_umap_{tag}.csv")
            continue
        # Match the physical plotting rectangle with equal x/y unit lengths.
        xy = coords.to_numpy()
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        ratio = (2.18 * 0.84) / (1.48 * 0.83)
        h = 1.06 * max(np.ptp(xy[:, 1]), np.ptp(xy[:, 0]) / ratio)
        half = np.array([ratio * h, h]) / 2
        limits = np.column_stack((center - half, center + half))
        for col, (key, method) in enumerate(METHODS.items()):
            column = f"{method}_Cluster"
            counts = frame.loc[frame[column] != -1, column].value_counts()
            check = metrics.loc[method]
            assert (len(counts), counts.sum(), len(frame)-counts.sum(), counts.max()) == (
                check.n_topics, check.core_docs, check.noise_docs, check.max_cluster_size)
            path = OUTPUT / f"fig04_{tag}_{key}.pdf"
            plot_panel(frame, column, 100 * row + col, path, limits)
            print(path.name, len(counts), counts.sum(), len(frame)-counts.sum())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappings-only", action="store_true",
                        help="Export the verified PMID-keyed coordinates without rendering panels.")
    main(parser.parse_args().mappings_only)
