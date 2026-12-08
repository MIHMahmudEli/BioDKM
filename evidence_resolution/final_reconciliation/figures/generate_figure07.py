"""Reconcile individual keyword occurrences and render Figure 7's four vector panels."""
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_figure04 import AUTH, ROOT, TAGS, verified

MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
DEP = ROOT / "evidence_resolution/dependent_v1/metrics"
DICTIONARY = ROOT / "kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py"
NAMES = ["TF-IDF", "BioBERT", "PubMedBERT", "SciBERT", "Sentence-MiniLM"]
METHODS = ["KMeans", "HDBSCAN", "Hierarchical"]
BRANCHES = ["C", "D", "A", "E", "G", "other"]
REP_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]
MODES = ["exact", "substring", "unmatched"]


def occurrences():
    assignments = ast.parse(DICTIONARY.read_text(encoding="utf8")).body
    literal, = [n.value for n in assignments if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "MESH_DATABASE" for t in n.targets)]
    mesh = ast.literal_eval(literal)
    assert len(mesh) == 112
    records = []
    for tag, name in zip(TAGS, NAMES):
        topics = pd.read_csv(verified(AUTH / f"kaggle_outputs/{tag}/topic_keywords_{tag}.csv"))
        assert not topics.duplicated(["method", "cluster"]).any()
        for topic in topics.itertuples():
            words = topic.top15_tfidf.split(", ")
            assert len(words) == 15 and all(words)
            for rank, word in enumerate(words, 1):
                w = word.strip().lower()
                key = w if w in mesh else next((k for k in mesh if w in k or k in w), None)
                uid, tree, heading, depth = mesh[key] if key else (None,) * 4
                prefix = tree[0] if tree else None
                group = (prefix if prefix in BRANCHES else "other") if key else None
                records.append(dict(representation=name, method=topic.method, cluster=topic.cluster,
                                    rank=rank, keyword=word, dictionary_key=key, uid=uid, tree=tree,
                                    heading=heading, depth=depth, branch=group,
                                    mode="exact" if key == w else "substring" if key else "unmatched"))
    data = pd.DataFrame(records)
    assert data["mode"].value_counts().to_dict() == dict(exact=2356, substring=138, unmatched=3341)
    return data


def reconcile(data):
    ref = pd.read_csv(MET/"mesh_grounding_all_methods.csv").set_index(["representation","method"])
    dep = pd.read_csv(DEP/"mesh_category_counts_authoritative.csv").set_index("representation")
    rates, depths, branches, checks = [], [], [], []
    for tag, rep in zip(TAGS, NAMES):
        for method in METHODS:
            group = data[(data.representation == rep) & (data.method == method)]
            key = dict(representation=rep, method=method)
            counts = group["mode"].value_counts().reindex(MODES, fill_value=0)
            hits = group[group["mode"] != "unmatched"]
            total, matched = len(group), len(hits)
            assert counts.sum() == total and counts.exact + counts.substring == matched
            row = dict(**key, evaluated=total, matched=matched, rate_pct=100*matched/total)
            for mode in MODES:
                row[mode] = counts[mode]
                row[mode+"_pct"] = 100*counts[mode]/total
            rates.append(row)
            stats = dict(n_topics=group.cluster.nunique(), evaluated_terms=total,
                         matched_occurrences=matched, unique_matched_terms=hits.keyword.nunique(),
                         mapping_rate=round(matched/total,4), mean_depth=round(hits.depth.mean(),3),
                         median_depth=hits.depth.median(), min_depth=hits.depth.min(), max_depth=hits.depth.max())
            for branch in BRANCHES:
                selected = hits[hits.branch == branch]
                n = len(selected)
                stats["cat_"+branch] = n
                if method == "HDBSCAN":
                    assert n == dep.loc[tag,branch]
                branches.append(dict(**key, branch=branch, count=n, matched=matched, pct=100*n/matched,
                                     substring=(selected["mode"]=="substring").sum()))
            assert sum(stats["cat_"+b] for b in BRANCHES) == matched
            distribution = hits.depth.value_counts().reindex(range(2,7),fill_value=0)
            assert distribution.sum() == matched
            for depth,n in distribution.items():
                depths.append(dict(**key,depth=depth,count=n,matched=matched,pct=100*n/matched))
            for field, value in stats.items():
                stored = ref.loc[(rep,method),field]
                assert value == stored, (rep,method,field,value,stored)
                checks.append(dict(**key,field=field,recomputed=value,reference=stored))
    frames = [pd.DataFrame(rows) for rows in (rates,depths,branches,checks)]
    for dataset,name in zip([data,*frames],["occurrences","mapping","depth","branches","validation"]):
        dataset.to_csv(MET/f"figure07_{name}.csv",index=False)
    return frames[:3]


def axes(left=.29, bottom=.19, top=.82):
    fig = plt.figure(figsize=(3.55,2.54))
    return fig.add_axes([left,bottom,.96-left,top-bottom])


def save(ax, name):
    ax.figure.savefig(ROOT/f"Paper/figures/fig07_{name}.pdf")
    plt.close(ax.figure)


def rep_ticks(ax):
    ax.set(yticks=range(5),yticklabels=NAMES,ylim=(4.55,-.55))
    ax.tick_params(axis="y", length=0)


def draw(rates,depths,branches):
    y = np.arange(5)
    ax = axes()
    for i,(method,color,marker) in enumerate(zip(METHODS,REP_COLORS,"oD^")):
        values = rates[rates.method == method].rate_pct
        ax.plot(values,y+(i-1)*.23,marker,ms=4.6,color=color,
                label="Ward" if method=="Hierarchical" else method)
    rep_ticks(ax)
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Mapped keyword occurrences (%)")
    ax.grid(axis="x",color=".90",lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center",bbox_to_anchor=(.45,1.04),ncol=3)
    save(ax,"rates")

    ax = axes()
    for i,method in enumerate(METHODS):
        rows = rates[rates.method == method]
        left = np.zeros(5)
        for mode,color,label in zip(MODES,["#357078","#E69F00","#dcdcdc"],
                                    ["Exact","Substring only","Unmatched"]):
            widths = rows[mode+"_pct"].to_numpy()
            ax.barh(y+(i-1)*.24,widths,left=left,height=.21,color=color,label=label if i==0 else None)
            left += widths
    rep_ticks(ax)
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Evaluated keyword occurrences (%)")
    ax.legend(loc="lower center",bbox_to_anchor=(.40,1.04),ncol=3)
    save(ax,"composition")

    ax = axes(.16,top=.77)
    for i,(rep,color) in enumerate(zip(NAMES,REP_COLORS)):
        rows = depths[(depths.representation==rep)&(depths.method=="HDBSCAN")]
        ax.bar(rows.depth+(i-2)*.145,rows.pct,width=.14,label=rep,color=color)
    tail = depths[(depths.method=="HDBSCAN") & (depths.depth==6) & (depths["count"]>0)]
    tail_label = "\n".join(f"{r.representation}: {r.count}/{r.matched}" for r in tail.itertuples())
    ax.annotate(tail_label,(6,.3),xytext=(6.45,20),ha="right",fontsize=6.8,
                arrowprops=dict(arrowstyle="-",lw=.6,color=".35"))
    ax.set(xticks=range(2,7),xlim=(1.5,6.5),xlabel="Recorded tree depth",
           ylabel="Matched occurrences (%)",ylim=(0,58))
    ax.legend(loc="lower center",bbox_to_anchor=(.50,1.04),ncol=3)
    save(ax,"depth")

    ax = axes(bottom=.26,top=.90)
    rows = branches[branches.method=="HDBSCAN"]
    pct = rows.pct.to_numpy().reshape(5,6)
    mesh = ax.pcolormesh(np.arange(7),np.arange(6),pct,cmap="Blues",vmin=0,vmax=100,
                         edgecolors="white",linewidth=.6)
    for (i,j),n in np.ndenumerate(rows["count"].to_numpy().reshape(5,6)):
        ax.text(j+.5,i+.5,str(n),ha="center",va="center",fontsize=8)
    ax.set(xticks=np.arange(6)+.5,xticklabels=BRANCHES,yticks=y+.5,yticklabels=NAMES,ylim=(5,0))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    bar = ax.figure.add_axes([.33,.16,.58,.038])
    cb = ax.figure.colorbar(mesh,cax=bar,orientation="horizontal",ticks=[0,50,100])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.set_label("Share of matched occurrences (%)",labelpad=1)
    save(ax,"branches")


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":7.5,
                         "axes.linewidth":.6,"ytick.labelsize":7,"xtick.labelsize":7,
                         "legend.fontsize":7,"legend.frameon":False,"legend.handlelength":1.1,
                         "legend.columnspacing":.8,"legend.handletextpad":.3})
    draw(*reconcile(occurrences()))
