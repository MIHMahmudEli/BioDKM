"""Render just the continuous-scale Figure 3(d) panel."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def render():
    data = pd.read_csv(ROOT / "evidence_resolution/final_reconciliation/metrics/figure03_cardinality_source.csv")
    styles = {"tfidf": ("o", "#0072B2"), "biobert": ("D", "#D55E00"),
              "pubmedbert": ("s", "#009E73"), "scibert": ("^", "#CC79A7"),
              "minilm": ("v", "#56B4E9")}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.46, 2.28))
        fig.subplots_adjust(left=.19, right=.96, bottom=.21, top=.83)
        for row in data.itertuples():
            marker, color = styles[row.tag]
            share = 100 * row.largest / row.core
            # An open square around the smaller triangle leaves both visible.
            outer = row.tag == "pubmedbert"
            ax.plot(row.n_topics, share, marker=marker, color=color, linestyle="none",
                    ms=8 if outer else 4.5, markerfacecolor="none" if outer else color,
                    label=row.representation if row.n_topics != 3 else "_nolegend_")
            if row.n_topics == 3:
                ax.annotate(f"{row.representation}  {share:.2f}%", (3, share),
                            xytext=(22, -12 if outer else 0), textcoords="offset points",
                            va="center", fontsize=7, arrowprops={"arrowstyle":"-", "lw":.6, "color":color})
        ax.set(xlim=(-5, 142), ylim=(0, 100), yticks=range(0,101,20),
               xticks=[3, 40, 80, 120], xlabel="Discovered topics",
               ylabel="Largest share of retained docs (%)")
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#eeeeee", lw=.5)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(.5,1.01), ncol=3, fontsize=6.5,
                  handlelength=1, columnspacing=.8, frameon=False)
        fig.savefig(ROOT / "Paper/figures/fig03d_cardinality.pdf")
        plt.close(fig)


if __name__ == "__main__":
    render()
