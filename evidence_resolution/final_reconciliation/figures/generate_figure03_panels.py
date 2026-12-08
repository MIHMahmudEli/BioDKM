"""Generate Figure 3 as four individual vector panels (no captions/titles).

Panel PDFs are composed as subfigures in main.tex. Every plotted value is read
from authoritative artifacts and verified against saved source CSVs.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[3]
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
OUT = ROOT / "Paper/figures"
KEEP = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
LAB = {"tfidf": "TF-IDF", "biobert": "BioBERT", "pubmedbert": "PubMedBERT",
       "scibert": "SciBERT", "minilm": "Sentence-MiniLM"}
ALG = ["KMeans", "HDBSCAN", "Hierarchical"]
ACOL = {"KMeans": "#0072B2", "HDBSCAN": "#D55E00", "Hierarchical": "#009E73"}
AMARK = {"KMeans": "o", "HDBSCAN": "D", "Hierarchical": "^"}
RCOL = {"tfidf": "#0072B2", "biobert": "#D55E00", "pubmedbert": "#009E73",
        "scibert": "#CC79A7", "minilm": "#56B4E9"}
RMARK = {"tfidf": "o", "biobert": "D", "pubmedbert": "s", "scibert": "^", "minilm": "v"}



def main():
    # ---- verified source data ----
    N = pd.read_csv(MET / "figure03_npmi_source.csv")
    C = pd.read_csv(MET / "figure03_coverage_source.csv")
    S = pd.read_csv(MET / "figure03_sizes_source.csv")
    Q = pd.read_csv(MET / "figure03_cardinality_source.csv")
    assert len(N) == 389 and len(C) == 5 and len(S) == 339 and len(Q) == 5
    for tag in KEEP:
        assignments = pd.read_csv(AV / tag / f"assignments_{tag}.csv").set_index("PMID", verify_integrity=True)
        topics = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
        assert len(assignments) == 14064
        for method in ALG:
            labels = assignments[f"{method}_Cluster"]
            assert labels.notna().all()
            sizes = labels[labels != -1].value_counts()
            scores = N[(N.tag == tag) & (N.method == method)].set_index("cluster").sort_index()
            source = topics[topics.method == method].set_index("cluster").sort_index()
            np.testing.assert_array_equal(scores.index, sizes.sort_index().index)
            np.testing.assert_array_equal(scores.n_docs, sizes.sort_index())
            np.testing.assert_allclose(scores.npmi, source.loc[scores.index, "npmi"], atol=1e-14, rtol=0)
            if method != "HDBSCAN":
                assert sizes.sum() == len(assignments) and len(sizes) == 5
                continue
            coverage = C[C.tag == tag].iloc[0]
            summary = Q[Q.tag == tag].iloc[0]
            assert sizes.sum() == coverage.retained == summary.core
            assert (labels == -1).sum() == coverage.noise
            assert round(100*sizes.sum()/len(labels), 2) == coverage.coverage_pct
            assert (len(sizes), sizes.max()) == (summary.n_topics, summary.largest)
            assert round(100*sizes.max()/sizes.sum(), 2) == summary.largest_pct
            np.testing.assert_array_equal(S[S.tag == tag].sort_values("rank")["size"], sizes.sort_values(ascending=False))

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.0, "axes.labelsize": 8.0, "xtick.labelsize": 7.2, "ytick.labelsize": 7.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7,
        "legend.fontsize": 6.8})

    def save(ax, name, adjust):
        fig = ax.figure
        fig.subplots_adjust(**adjust)
        with PdfPages(OUT / name) as pdf:
            pdf.savefig(fig, bbox_inches=None, pad_inches=0.015)
        plt.close(fig)

    # ---------- (a) per-topic NPMI ----------
    fig, ax = plt.subplots(figsize=(3.46, 2.28))
    for j, tag in enumerate(KEEP):
        for k, method in enumerate(ALG):
            x = j * 3 + k
            vals = N[(N.tag == tag) & (N.method == method)].npmi.values
            if len(vals) >= 10:
                ax.boxplot([vals], positions=[x], widths=0.70, patch_artist=True,
                           flierprops=dict(marker="D", markersize=2.8, markeredgecolor=ACOL[method], markerfacecolor="none"),
                           boxprops=dict(facecolor="white", edgecolor=ACOL[method], lw=0.8),
                           medianprops=dict(color=ACOL[method], lw=1.0),
                           whiskerprops=dict(color=ACOL[method], lw=0.7),
                           capprops=dict(color=ACOL[method], lw=0.7))
            else:
                ax.plot(x + np.linspace(-0.30, 0.30, len(vals)), np.sort(vals), marker=AMARK[method], linestyle="none",
                        ms=4.2, color=ACOL[method], zorder=4)
    ax.set_xticks([j * 3 + 1 for j in range(5)])
    ax.set_xticklabels(["TF-IDF","BioBERT","PubMed\nBERT","SciBERT","Sentence\nMiniLM"], fontsize=6.8)
    ax.set_xlim(-0.7, 14.7)
    ax.set_ylabel("Per-topic NPMI")
    ax.axhline(0, color="#BBBBBB", lw=0.5)
    ax.grid(axis="y", color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    handles = [Line2D([0], [0], marker=AMARK[m], color=ACOL[m], linestyle="none", markersize=5,
                      markeredgewidth=0.6, markeredgecolor="white", label="Ward" if m == "Hierarchical" else m) for m in ALG]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
              frameon=False, handletextpad=0.2, columnspacing=1.0)
    save(ax, "fig03a_npmi.pdf", dict(left=0.155, right=0.985, top=0.78, bottom=0.24))

    # ---------- (b) coverage ----------
    fig, ax = plt.subplots(figsize=(3.46, 2.28))
    y = np.arange(5)
    ax.barh(y, C.retained / 14064 * 100, color="#4C9F70", height=0.62)
    ax.barh(y, C.noise / 14064 * 100, left=C.retained / 14064 * 100,
            color="#D9D9D9", height=0.62)
    for i, (_, r) in enumerate(C.iterrows()):
        ax.text(r.coverage_pct / 2, i, f"{r.coverage_pct:.2f}%", va="center", ha="center", fontsize=7)
        if r.noise > 500:
            ax.text(100 - r.noise / 14064 * 100 / 2, i, f"{r.noise:,}", va="center", ha="center",
                    fontsize=6.2, color="#444444")
    ax.set_yticks(y); ax.set_yticklabels(C.representation)
    ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Documents (%)")
    ax.grid(axis="x", color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    handles = [Line2D([0], [0], marker="s", color="#4C9F70", linestyle="none", markersize=6, label="assigned (core)"),
               Line2D([0], [0], marker="s", color="#D9D9D9", linestyle="none", markersize=6, label="excluded (noise)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False, handletextpad=0.2, columnspacing=0.9)
    save(ax, "fig03b_coverage.pdf", dict(left=0.30, right=0.95, top=0.78, bottom=0.21))

    # ---------- (c) cluster-size ranks ----------
    fig, ax = plt.subplots(figsize=(3.46, 2.28))
    for tag in KEEP:
        g = S[S.tag == tag].sort_values("rank")
        ax.plot(g["rank"], g["size"], marker=RMARK[tag], markersize=3.0,
                linestyle="-", lw=0.8, color=RCOL[tag], label=LAB[tag])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.set_xlabel("Cluster rank (descending size)")
    ax.set_ylabel("Documents per cluster")
    ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5,1.02), frameon=False, fontsize=6.5, ncol=3, columnspacing=0.8, handlelength=1.2)
    save(ax, "fig03c_sizes.pdf", dict(left=0.175, right=0.98, top=0.76, bottom=0.21))

    # ---------- (d) cardinality vs imbalance ----------
    from generate_figure03d import render
    render()

    print("PANELS_WRITTEN")
    for f in ["fig03a_npmi.pdf", "fig03b_coverage.pdf", "fig03c_sizes.pdf", "fig03d_cardinality.pdf"]:
        print(f, (OUT / f).stat().st_size)


if __name__ == "__main__":
    main()
