"""Generate Figure 3: Topic Coherence, Granularity and Partition Structure.

Four panels: (a) per-topic NPMI distributions (boxplots for n>=10, individual
observations for small-n configs); (b) HDBSCAN document coverage; (c) descending
cluster-size rank distributions (log-log); (d) topic count vs largest-cluster
proportion. All values from authoritative artifacts.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
FIG = ROOT / "Paper/figures/topic_coherence_granularity_structure.pdf"
KEEP = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
LAB = {"tfidf": "TF-IDF", "biobert": "BioBERT", "pubmedbert": "PubMedBERT",
       "scibert": "SciBERT", "minilm": "Sentence-MiniLM"}

# consistent representation palette (Okabe-Ito derivative)
REPCOL = {"tfidf": "#0072B2", "biobert": "#D55E00", "pubmedbert": "#009E73",
          "scibert": "#CC79A7", "minilm": "#56B4E9"}
ALGCOL = {"KMeans": "#0072B2", "HDBSCAN": "#D55E00", "Hierarchical": "#009E73"}
ALGMARK = {"KMeans": "o", "HDBSCAN": "D", "Hierarchical": "^"}



def main():
    npmi_rows, size_rows, cov_rows, card_rows = [], [], [], []
    for tag in KEEP:
        K = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
        A = pd.read_csv(AV / tag / f"assignments_{tag}.csv")
        assert len(A) == 14064 and A.PMID.nunique() == 14064
        for method in ["KMeans", "HDBSCAN", "Hierarchical"]:
            g = K[K.method == method].sort_values("cluster")
            for _, r in g.iterrows():
                npmi_rows.append({"representation": LAB[tag], "tag": tag, "method": method,
                                  "cluster": int(r.cluster), "n_docs": int(r.n_docs),
                                  "npmi": float(r.npmi)})
        lab = A.HDBSCAN_Cluster.values
        mask = lab != -1
        sizes = pd.Series(lab[mask]).value_counts()
        total = len(A)
        cov_rows.append({"representation": LAB[tag], "tag": tag,
                         "retained": int(mask.sum()), "noise": int((~mask).sum()),
                         "coverage_pct": round(100 * mask.mean(), 2)})
        card_rows.append({"representation": LAB[tag], "tag": tag,
                          "n_topics": int(len(sizes)), "largest": int(sizes.max()),
                          "core": int(mask.sum()),
                          "largest_pct": round(100 * sizes.max() / mask.sum(), 2),
                          "median_size": float(sizes.median())})
        for rank, (c, n) in enumerate(sizes.sort_values(ascending=False).items(), 1):
            size_rows.append({"representation": LAB[tag], "tag": tag, "rank": rank,
                              "size": int(n), "share_pct": round(100 * n / mask.sum(), 3)})

    N = pd.DataFrame(npmi_rows); S = pd.DataFrame(size_rows)
    C = pd.DataFrame(cov_rows); Q = pd.DataFrame(card_rows)
    N.to_csv(MET / "figure03_npmi_source.csv", index=False)
    S.to_csv(MET / "figure03_sizes_source.csv", index=False)
    C.to_csv(MET / "figure03_coverage_source.csv", index=False)
    Q.to_csv(MET / "figure03_cardinality_source.csv", index=False)
    assert len(N) == 389 and len(C) == 5 and len(Q) == 5

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 5.0))
    fig.subplots_adjust(left=0.100, right=0.945, top=0.90, bottom=0.155, wspace=0.34, hspace=0.52)

    # ---- (a) per-topic NPMI ----
    a = ax[0, 0]
    xs, widths = [], 0.72
    for j, tag in enumerate(KEEP):
        for k, method in enumerate(["KMeans", "HDBSCAN", "Hierarchical"]):
            x = j * 3 + k
            vals = N[(N.tag == tag) & (N.method == method)].npmi.values
            xs.append(x)
            if len(vals) >= 10:
                bp = a.boxplot([vals], positions=[x], widths=widths, showfliers=False,
                               patch_artist=True, boxprops=dict(facecolor="white", edgecolor=ALGCOL[method], lw=0.8),
                               medianprops=dict(color=ALGCOL[method], lw=1.0),
                               whiskerprops=dict(color=ALGCOL[method], lw=0.7),
                               capprops=dict(color=ALGCOL[method], lw=0.7))
                a.plot([x], [vals.mean()], marker="_", ms=8, color=ALGCOL[method], zorder=4)
            else:
                a.plot(np.full(len(vals), x), vals, marker=ALGMARK[method], linestyle="none",
                       ms=4.2, color=ALGCOL[method], zorder=4)
    a.set_xticks([j * 3 + 1 for j in range(5)])
    a.set_xticklabels([LAB[t] for t in KEEP], rotation=18, ha="right")
    a.set_xlim(-0.7, 14.7)
    a.set_ylabel("Per-topic NPMI")
    a.text(0.02, 0.96, "n = 132/88/3/3/113 (HDBSCAN); 5 each (KMeans, Ward)",
           transform=a.transAxes, fontsize=6.2, va="top", color="#444444")
    a.set_title("(a) Per-topic NPMI distributions", loc="left", fontweight="bold")
    a.axhline(0, color="#BBBBBB", lw=0.5)
    a.grid(axis="y", color="#EEEEEE", lw=0.5); a.set_axisbelow(True)

    # ---- (b) coverage ----
    b = ax[0, 1]
    y = np.arange(5)
    b.barh(y, C.retained / 14064 * 100, color="#4C9F70", height=0.62, label="assigned (core)")
    b.barh(y, C.noise / 14064 * 100, left=C.retained / 14064 * 100,
           color="#D9D9D9", height=0.62, label="excluded (noise)")
    for i, (_, r) in enumerate(C.iterrows()):
        b.text(r.coverage_pct / 2, i, f"{r.coverage_pct:.2f}%", va="center", ha="center", fontsize=7)
        if r.noise > 500:
            b.text(100 - r.noise / 14064 * 100 / 2, i, f"{r.noise:,}", va="center", ha="center", fontsize=6, color="#444444")
    b.set_yticks(y); b.set_yticklabels(C.representation)
    b.set_xlim(0, 100); b.set_xlabel("Documents (%)")
    b.set_title("(b) HDBSCAN document coverage", loc="left", fontweight="bold")
    b.text(0.99, 0.03, "green = core, gray = noise\nKMeans / Ward: 100% retained",
           transform=b.transAxes, ha="right", va="bottom", fontsize=6.0, color="#333333",
           bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))

    # ---- (c) cluster-size rank distributions ----
    c = ax[1, 0]
    for tag in KEEP:
        g = S[S.tag == tag].sort_values("rank")
        c.plot(g["rank"], g["size"], marker=ALGMARK["HDBSCAN"], markersize=3.2,
               linestyle="-", lw=0.8, color=REPCOL[tag], label=LAB[tag])
    c.set_xscale("log"); c.set_yscale("log")
    c.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    c.set_xlabel("Cluster rank (descending size)")
    c.set_ylabel("Documents per cluster")
    c.set_title("(c) HDBSCAN cluster-size ranks", loc="left", fontweight="bold")
    c.grid(color="#EEEEEE", lw=0.5); c.set_axisbelow(True)
    c.legend(loc="upper right", frameon=False, fontsize=6.2, ncol=2)

    # ---- (d) cardinality vs imbalance ----
    d = ax[1, 1]
    for _, r in Q.iterrows():
        d.plot(r.n_topics, r.largest_pct, marker="D", ms=5.5, color=REPCOL[r["tag"]], linestyle="none")
        off = {"biobert": (6, -10), "tfidf": (6, 5), "minilm": (6, -10),
               "pubmedbert": (6, -10), "scibert": (6, 5)}[r["tag"]]
        d.annotate(LAB[r["tag"]], (r.n_topics, r.largest_pct), textcoords="offset points",
                   xytext=off, fontsize=6.4)
    d.set_xscale("log"); d.set_yscale("log")
    d.set_xlabel("Discovered topics (log)")
    d.set_ylabel("Largest-cluster share of core (%)")
    d.set_title("(d) Cardinality and partition imbalance", loc="left", fontweight="bold")
    d.set_xlim(2, 300); d.set_ylim(3, 130)
    d.grid(color="#EEEEEE", lw=0.5); d.set_axisbelow(True)
    d.text(0.28, 0.62, "PubMedBERT / SciBERT:\n3 topics, >94% in one cluster",
           transform=d.transAxes, fontsize=6.2, va="center", color="#7A3B8D")

    with PdfPages(FIG) as pdf:
        info = pdf.infodict(); info["Title"] = "Topic coherence, granularity and partition structure"
        info["Creator"] = "generate_figure03.py"
        pdf.savefig(fig, bbox_inches=None, pad_inches=0.02)
    fig.savefig(FIG.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("FIGURE03_WRITTEN", FIG, "rows", len(N), len(S), len(C), len(Q))


if __name__ == "__main__":
    main()
