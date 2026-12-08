"""Validate saved stability assignments without fitting any models; export six vector panels."""
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from generate_figure04 import AUTH, ROOT, verified

FINAL = ROOT / "evidence_resolution/final_reconciliation"
MET = FINAL/"metrics"
OUT = ROOT/"Paper/figures"
REPCOL = {"tfidf":"#0072B2","biobert":"#D55E00","pubmedbert":"#009E73",
          "scibert":"#CC79A7","minilm":"#56B4E9"}
ALGMARK = {"KMeans":"o","HDBSCAN":"D","Hierarchical":"^"}
REPS = list(REPCOL)
NAMES = ["TF-IDF", "BioBERT", "PubMedBERT", "SciBERT", "MiniLM"]
METHODS = ["KMeans", "HDBSCAN", "Hierarchical"]
KEY = ["representation", "method", "fold"]


def validate():
    fixed = pd.read_csv(ROOT/"evidence_resolution/dependent_v1/metrics/subsampling_stability_authoritative.csv").set_index(KEY)
    refit = pd.read_csv(MET/"projection_refit_stability.csv").set_index(KEY)
    labels = pd.read_csv(FINAL/"projection_refit/refit_assignments.csv",
                         dtype={k:"category" for k in ["representation", "method", "variant"]})
    assert fixed.index.is_unique and refit.index.is_unique and len(fixed)==len(refit)==150
    assert len(labels)==150*11251*2
    groups = labels.groupby(KEY, observed=True)
    rows = []
    for rep in REPS:
        full = pd.read_csv(verified(AUTH/f"kaggle_outputs/{rep}/assignments_{rep}.csv")).set_index("PMID")
        assert len(full)==14064 and full.index.is_unique
        for fold in range(10):
            idx = np.sort(np.random.RandomState(42+fold).choice(len(full),11251,replace=False))
            expected = full.iloc[idx]
            for method in METHODS:
                key = (rep,method,fold)
                f, r = fixed.loc[key], refit.loc[key]
                g = groups.get_group(key)
                reference = expected[f"{method}_Cluster"].to_numpy()
                partitions = []
                for variant in ["fixed_projection_refit","refit"]:
                    part = g[g.variant==variant].set_index("PMID")
                    pd.testing.assert_index_equal(part.index,expected.index)
                    partitions.append(part.Cluster.to_numpy())
                a,b = partitions
                record = dict(zip(KEY,key))
                for label,x,y,saved_ari,saved_ami in [
                    ("fixed",reference,a,f.ARI,f.AMI), ("refit",reference,b,r.ARI_vs_full,r.AMI_vs_full),
                    ("direct",a,b,r.ARI_vs_fixed_projection,r.AMI_vs_fixed_projection)]:
                    for metric,fn,saved in [("ari",adjusted_rand_score,saved_ari),
                                            ("ami",adjusted_mutual_info_score,saved_ami)]:
                        value = fn(x,y)
                        record[f"{label}_{metric}"] = saved
                        record[f"check_{label}_{metric}"] = value
                        assert round(value,4)==saved, (key,label,metric,value,saved)
                keep = b!=-1
                assert (keep.sum(),len(np.unique(b[keep])),(~keep).sum())==(r.core_refit,r.topics_refit,r.noise_refit)
                assert round(100*keep.mean(),2)==r.coverage_pct and f.n_docs==r.n_common_docs==len(b)
                for part,score in [(a,f.noise_agreement),(b,r.noise_agreement_vs_full)]:
                    assert round(np.mean((part==-1)==(reference==-1)),4)==score
                record.update(pmid_sha256=hashlib.sha256(expected.index.to_numpy("<i8").tobytes()).hexdigest(),
                              topics=r.topics_refit,coverage=r.coverage_pct,silhouette=r.silhouette_refit)
                rows.append(record)
    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(MET/"figure14_validation.csv",index=False)
    metrics = ["fixed_ari","refit_ari","fixed_ami","refit_ami"]
    precise = all_rows.copy()
    for metric in metrics:
        precise[metric] = precise["check_" + metric]
    means = precise.groupby(KEY[:2])[metrics].mean()
    means.to_csv(MET/"figure14_means.csv")
    obs = precise[precise.method=="HDBSCAN"][["representation","fold","refit_ari","topics","coverage","silhouette"]].copy()
    obs["median_ari"] = obs.groupby("representation").refit_ari.transform("median")
    obs.to_csv(MET/"figure14_observations.csv",index=False)
    return means,obs


def export(fig, name):
    fig.savefig(OUT/f"fig14{name}.pdf")
    plt.close(fig)


def draw(means, obs):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    for letter,metric in zip("abcd",["fixed_ari","refit_ari","fixed_ami","refit_ami"]):
        matrix = means[metric].unstack().loc[REPS,METHODS].to_numpy()
        fig = plt.figure(figsize=(3.55,2.0))
        ax = fig.add_axes([.23,.15,.58,.81])
        mesh = ax.pcolormesh(matrix,cmap="viridis",vmin=0,vmax=1,edgecolors="white",linewidth=.6)
        assert matrix.min()>=0 and matrix.max()<=1  # Means, not a clipping rule for folds.
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j+.5,i+.5,f"{v:.3f}",ha="center",va="center",color="white" if v<.47 else "black")
        ax.set(xticks=np.arange(3)+.5,xticklabels=["KMeans","HDBSCAN","Ward"],
               yticks=np.arange(5)+.5,yticklabels=NAMES,ylim=(5,0))
        ax.tick_params(length=0,labelsize=7)
        cb = fig.colorbar(mesh,cax=fig.add_axes([.85,.15,.028,.81]),ticks=[0,.25,.5,.75,1])
        cb.solids.set_rasterized(False)
        cb.ax.tick_params(labelsize=7,length=2)
        export(fig,letter+"_"+metric)
    for paired in [True,False]:
        fig = plt.figure(figsize=(3.55,2.38))
        ax = fig.add_axes([.23,.20,.73,.75])
        ax.set(yticks=range(5),yticklabels=NAMES,ylim=(4.55,-.55),xlim=(-.055,1.025),
               xlabel="ARI against full partition")
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",lw=.45,color=".88")
        ax.set_axisbelow(True)
        for i,rep in enumerate(REPS):
            color = REPCOL[rep]
            if paired:
                for j,method in enumerate(METHODS):
                    row = means.loc[(rep,method)]
                    y = i+(j-1)*.26
                    ax.plot([row.fixed_ari,row.refit_ari],[y,y],color=color,lw=.8)
                    for value,fill in [(row.fixed_ari,"white"),(row.refit_ari,color)]:
                        ax.plot(value,y,ALGMARK[method],ms=5 if fill=="white" else 3.2,mec=color,mfc=fill)
            else:
                g = obs[obs.representation==rep].sort_values("fold")
                ax.plot(g.refit_ari, i+np.linspace(-.43,.33,10),"D",color=color,ms=2.1)
                ax.plot(g.median_ari.iloc[0],i+.44,"|",color="black",ms=4.2,mew=1.2)
        export(fig,"e_paired_stability" if paired else "f_refit_observations")


if __name__=="__main__":
    draw(*validate())
