"""Recompute cross-representation agreement and lexical recovery from archived labels and terms."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from generate_figure04 import AUTH, ROOT, verified
from generate_figure14 import METHODS, NAMES, REPCOL, REPS

DEP = ROOT/"evidence_resolution/dependent_v1"
MET = ROOT/"evidence_resolution/final_reconciliation/metrics"
OUT = ROOT/"Paper/figures"


def evaluate():
    agreement_file = DEP/"metrics/cross_representation_ari_ami.csv"
    sentinel_file = DEP/"metrics/sentinel_topic_replication.csv"
    archived = pd.read_csv(agreement_file).set_index(["rep_a","rep_b","method"])
    recovery = pd.read_csv(sentinel_file).set_index(["representation","sentinel_rank"])
    assert archived.index.is_unique and len(archived)==30
    assert recovery.index.is_unique and len(recovery)==36
    inputs = [agreement_file,sentinel_file,DEP/"scripts/recompute_stability.py"]
    labels, topics, terms = {}, {}, {}
    for rep in REPS:
        base = AUTH/f"kaggle_outputs/{rep}"
        a, k = verified(base/f"assignments_{rep}.csv"), verified(base/f"topic_keywords_{rep}.csv")
        inputs.extend([a,k])
        frame = pd.read_csv(a).set_index("PMID").sort_index()
        assert frame.index.is_unique and len(frame)==14064 and frame.notna().all().all()
        labels[rep] = frame
        pd.testing.assert_index_equal(frame.index,labels[REPS[0]].index)
        t = pd.read_csv(k).query("method == 'HDBSCAN'").set_index("cluster")
        assert t.index.is_unique
        sizes = frame.HDBSCAN_Cluster.value_counts().drop(-1)
        pd.testing.assert_series_equal(sizes.sort_index(),t.n_docs.sort_index(),check_names=False)
        topics[rep] = t
        selected = t.sort_values("npmi",ascending=False).head(10)
        terms[rep] = {c:set(w.strip() for w in text.split(",")) for c,text in selected.top15_tfidf.items()}
        assert all(len(words)==15 for words in terms[rep].values())
    cells = []
    for method in METHODS:
        for i,a in enumerate(REPS):
            for j,b in enumerate(REPS):
                x,y = [labels[r][method+"_Cluster"] for r in (a,b)]
                ari = adjusted_rand_score(x,y)
                ami = adjusted_mutual_info_score(x,y,average_method="arithmetic")
                if i==j:
                    np.testing.assert_allclose([ari,ami],[1,1],atol=1e-14,rtol=0)
                else:
                    ref = archived.loc[(a,b,method) if i<j else (b,a,method)]
                    assert (round(ari,4),round(ami,4)) == (ref.ARI,ref.AMI)
                cells.append(dict(method=method,rep_a=a,rep_b=b,n=len(x),ari=ari,ami=ami))
    cells = pd.DataFrame(cells)
    for _,g in cells.groupby("method"):
        for metric in ["ari","ami"]:
            matrix = g.pivot(index="rep_a",columns="rep_b",values=metric)
            np.testing.assert_allclose(matrix,matrix.T,atol=1e-13,rtol=0)
    sentinels = []
    for rep,t in topics.items():
        for rank,(cluster,row) in enumerate(t.sort_values("npmi",ascending=False).head(10).iterrows(),1):
            words = terms[rep][cluster]
            matches = []
            for other in REPS:
                if other!=rep:
                    for target,kw in terms[other].items():
                        matches.append((len(words & kw)/len(words | kw),other,target))
            score,other,target = max(matches,key=lambda match:match[0])
            ref = recovery.loc[rep,rank]
            recovered = score>=.30
            assert (round(score,4),other,recovered)==(ref.max_keyword_jaccard,ref.best_match_representation,
                                                     ref["replicated_jaccard_ge_0.3"])
            sentinels.append(dict(representation=rep,rank=rank,cluster=cluster,npmi=row.npmi,
                                  keywords=row.top15_tfidf,candidates=len(matches),max_jaccard=score,
                                  best_rep=other,best_cluster=target,best_keywords=topics[other].loc[target,"top15_tfidf"],
                                  tied_maxima=sum(m[0]==score for m in matches),recovered=recovered))
    sentinels = pd.DataFrame(sentinels)
    counts = sentinels.groupby("representation").recovered.agg(["sum","size","mean"]).loc[REPS]
    counts.columns = ["recovered","selected","proportion"]
    assert counts.recovered.sum()==23 and counts.selected.sum()==36
    cells.to_csv(MET/"figure15_agreement.csv",index=False)
    sentinels.to_csv(MET/"figure15_sentinels.csv",index=False)
    counts.to_csv(MET/"figure15_recovery.csv")
    provenance = dict(files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                      sorted_pmid_sha256=hashlib.sha256(labels[REPS[0]].index.to_numpy("<i8").tobytes()).hexdigest(),
                      inventories={rep:len(t) for rep,t in topics.items()},agreement_pairs_checked=len(archived),
                      max_symmetric_error_tolerance=1e-13,sentinel_rows_checked=len(recovery))
    (MET/"figure15_validation.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf8")
    return cells,sentinels,counts


def export(fig,name):
    fig.savefig(OUT/f"fig15{name}.pdf")
    plt.close(fig)


def draw(cells,sentinels,counts):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    for col,metric in enumerate(["ari","ami"]):
        for i,method in enumerate(METHODS):
            m = cells[cells.method==method].pivot(index="rep_a",columns="rep_b",values=metric).loc[REPS,REPS]
            fig = plt.figure(figsize=(3.55,2.18))
            ax = fig.add_axes([.23,.17,.58,.79])
            mesh = ax.pcolormesh(m,cmap="RdBu",vmin=-1,vmax=1,edgecolors="white",linewidth=.45)
            for (y,x),v in np.ndenumerate(m.to_numpy()):
                ax.text(x+.5,y+.5,f"{v:.4f}",ha="center",va="center",fontsize=7,color="white" if abs(v)>.62 else "black")
            ax.set(xticks=np.arange(5)+.5,xticklabels=["TF-IDF","Bio\nBERT","PubMed\nBERT","Sci\nBERT","MiniLM"],
                   yticks=np.arange(5)+.5,yticklabels=NAMES,ylim=(5,0))
            ax.tick_params(length=0,labelsize=7)
            cb = fig.colorbar(mesh,cax=fig.add_axes([.85,.17,.032,.79]),ticks=[-1,-.5,0,.5,1])
            cb.solids.set_rasterized(False)
            cb.ax.tick_params(labelsize=7,length=2)
            name = "ward" if method=="Hierarchical" else method.lower()
            export(fig,f"{'abcdef'[3*col+i]}_{name}_{metric}")
    for individual in [True,False]:
        fig = plt.figure(figsize=(3.55,2.35))
        ax = fig.add_axes([.23,.22,.73,.74])
        ax.set(yticks=range(5),yticklabels=NAMES,ylim=(4.55,-.55),xlim=(-.025,1.025),
               xticks=np.linspace(0,1,6),xlabel="Maximum keyword Jaccard" if individual else "Proportion recovered")
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="y",length=0)
        if individual:
            ax.axvline(.30,color=".35",ls="--",lw=.85)
            ax.text(.30,.98,"0.30",ha="center",va="top",transform=ax.get_xaxis_transform(),
                    fontsize=7,backgroundcolor="white")
        for i,rep in enumerate(REPS):
            if individual:
                g = sentinels[sentinels.representation==rep].sort_values("rank")
                ax.plot(g.max_jaccard,i+np.linspace(-.40,.40,len(g)),"o",ms=2.2,
                        color=REPCOL[rep],markeredgewidth=0)
            else:
                r = counts.loc[rep]
                ax.plot(r.proportion,i,"o",ms=5,color=REPCOL[rep])
                left = r.proportion>.86
                ax.annotate(f"{int(r.recovered)}/{int(r.selected)}",(r.proportion,i),
                            xytext=(-6 if left else 6,0),textcoords="offset points",va="center",
                            ha="right" if left else "left")
        export(fig,"g_sentinel_jaccard" if individual else "h_topic_recovery")


if __name__=="__main__":
    draw(*evaluate())
    products = [*OUT.glob("fig15?_*.pdf"), *MET.glob("figure15_*.csv"), MET/"figure15_validation.json"]
    (MET/"figure15_hashes.json").write_text(json.dumps({
        p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(products)
    },indent=2)+"\n",encoding="utf8")
