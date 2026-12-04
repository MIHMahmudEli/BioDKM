"""Replay the saved conditional statistics and export independent Figure 17 panels."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn import config_context
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from generate_figure10 import AUTH, DEP, MET, ROOT, corpus, verified
from generate_figure14 import NAMES, REPCOL, REPS

OUT = ROOT/"Paper/figures"
SHORT = dict(zip(REPS,["TF-IDF","Bio","PubMed","Sci","MiniLM"]))


def evaluate():
    boot_path = DEP/"metrics/bootstrap_intervals_dependent.csv"
    pair_path = DEP/"metrics/effect_sizes_multiplicity_adjusted.csv"
    check_path = MET/"statistical_verification.csv"
    sens_path = MET/"npmi_convention_sensitivity.csv"
    inputs = [boot_path,pair_path,check_path,sens_path,DEP/"scripts/recompute_statistics.py",
              MET.parent/"scripts/npmi_convention_sensitivity.py",AUTH/"kaggle_outputs/biobert/pubmed_dataset.csv"]
    boot = pd.read_csv(boot_path).set_index(["representation","level"])
    pairs_ref = pd.read_csv(pair_path).set_index(["rep_a","rep_b"])
    check = pd.read_csv(check_path).set_index("pair")
    sens = pd.read_csv(sens_path).set_index(["representation","method"])
    docs = corpus()
    cv = CountVectorizer(min_df=5,max_df=.95,binary=True,stop_words="english")
    binary = cv.fit_transform(docs).tocsc()
    rng = np.random.default_rng(42)
    intervals, draws, topic_rows, comparisons, validation = [], [], [], [], []
    scores = {}
    for rep in REPS:
        base = AUTH/f"kaggle_outputs/{rep}"
        paths = [verified(base/f"{stem}_{rep}.csv") for stem in ["topic_keywords","assignments","umap"]]
        inputs.extend(paths)
        keywords, assignments, xy = [pd.read_csv(p) for p in paths]
        pd.testing.assert_index_equal(assignments.set_index("PMID").index,docs.index)
        xy = xy[["UMAP1","UMAP2"]].to_numpy()
        assert xy.shape==(len(docs),2)
        for method, group in keywords.groupby("method",sort=False):
            labels = assignments[f"{method}_Cluster"]
            sizes = labels[labels!=-1].value_counts()
            penalties, absent, total = [], 0, 0
            for row in group.itertuples():
                assert sizes[row.cluster]==row.n_docs
                words = [w.strip() for w in row.top15_tfidf.split(",")][:10]
                ids = [cv.vocabulary_[w] for w in words if w in cv.vocabulary_]
                subset = binary[:,ids]
                prob = (subset.T @ subset).toarray()/len(docs)
                a,b = np.triu_indices(len(ids),1)
                joint = prob[a,b]
                valid = joint>0
                p = joint[valid]
                prod = (prob.diagonal()[a]*prob.diagonal()[b])[valid]
                values = np.clip(np.log(p/(prod+1e-12))/-np.log(p+1e-12),-1,1)
                skip = values.mean()
                penalty = (values.sum()-(~valid).sum())/len(joint)
                np.testing.assert_allclose(skip,row.npmi,rtol=0,atol=1e-12)
                penalties.append(penalty)
                absent += (~valid).sum()
                total += len(joint)
                topic_rows.append(dict(rep=rep,method=method,cluster=row.cluster,n_docs=row.n_docs,
                                       npmi=row.npmi,penalty=penalty,absent=(~valid).sum(),pairs=len(joint)))
            ref = sens.loc[rep,method]
            assert (absent,total,len(group),round(group.npmi.mean(),4),round(np.mean(penalties),4))==(
                ref.zero_cooc_pairs,ref.pair_count,ref.n_scored,ref.npmi_authoritative_skip,ref.npmi_historical_penalty)
        x = keywords.loc[keywords.method=="HDBSCAN","npmi"].to_numpy()
        scores[rep] = x
        topic_draws = [rng.choice(x,len(x),replace=True).mean() for _ in range(1000)]
        labels = assignments.HDBSCAN_Cluster.to_numpy()
        core = np.flatnonzero(labels!=-1)
        full = silhouette_score(xy[core],labels[core])
        doc_draws = []
        for _ in range(100):
            idx = rng.choice(core,2000,replace=False)
            assert np.unique(labels[idx]).size>1
            doc_draws.append(silhouette_score(xy[idx],labels[idx]))
        for level,samples,estimate,n in [("topic",topic_draws,x.mean(),len(x)),("document",doc_draws,full,len(core))]:
            lo,hi = np.percentile(samples,[2.5,97.5],method="linear")
            ref = boot.loc[rep,level]
            assert (ref.seed,ref.n_obs,ref.n_boot)==(42,n,len(samples))
            assert tuple(np.round([estimate,lo,hi],4))==(ref.estimate,ref.ci_low,ref.ci_high)
            validation.append(dict(rep=rep,level=level,seed=42,replace=level=="topic",
                                   saved_estimate=ref.estimate,saved_low=ref.ci_low,saved_high=ref.ci_high,
                                   estimate_difference=estimate-ref.estimate,low_difference=lo-ref.ci_low,
                                   high_difference=hi-ref.ci_high))
            intervals.append(dict(rep=rep,level=level,n=n,draw_size=n if level=="topic" else 2000,
                                  repetitions=len(samples),estimate=estimate,low=lo,high=hi))
            draws.extend(dict(rep=rep,level=level,draw=i,value=v) for i,v in enumerate(samples))
    for a,b in combinations(REPS,2):
        x,y = scores[a],scores[b]
        u,p = mannwhitneyu(x,y,alternative="two-sided",method="auto")
        variance = ((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2)
        d = (x.mean()-y.mean())/np.sqrt(variance)
        ref,verification = pairs_ref.loc[a,b],check.loc[f"{a}-{b}"]
        assert (len(x),len(y),u,round(d,4))==(ref.n_a,ref.n_b,ref.U,ref.cohens_d)
        assert (len(x),len(y),u,round(d,4))==(verification.n_a_true,verification.n_b_true,
                                             verification.U_recomputed,verification.d_recomputed)
        np.testing.assert_allclose([ref.p_raw,verification.p_recomputed],p,atol=1e-14,rtol=0)
        comparisons.append(dict(a=a,b=b,n_a=len(x),n_b=len(y),U=u,d=d,p_raw=p))
    pairs = pd.DataFrame(comparisons)
    order = pairs.p_raw.sort_values()
    adjusted = np.minimum(1,np.maximum.accumulate(order.to_numpy()*np.arange(10,0,-1)))
    pairs["p_holm"] = pd.Series(adjusted,index=order.index)
    for row in pairs.itertuples():
        np.testing.assert_allclose(row.p_holm,pairs_ref.loc[(row.a,row.b),"p_holm"],atol=1e-14,rtol=0)
    topics = pd.DataFrame(topic_rows)
    sensitivity = topics.groupby(["rep","method"],sort=False).agg(
        skip=("npmi","mean"),penalty=("penalty","mean"),absent=("absent","sum"),pairs=("pairs","sum")).reset_index()
    intervals = pd.DataFrame(intervals)
    for name,df in [("intervals",intervals),("draws",pd.DataFrame(draws)),("topics",topics),
                    ("comparisons",pairs),("conventions",sensitivity),("resampling_validation",pd.DataFrame(validation))]:
        df.to_csv(MET/f"figure17_{name}.csv",index=False)
    return intervals,topics,pairs,sensitivity,inputs


def panel(labels,xlabel,limits):
    fig = plt.figure(figsize=(3.55,2.20))
    ax = fig.add_axes([.29,.22,.67,.74])
    ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.5),xlabel=xlabel,xlim=limits)
    ax.tick_params(labelsize=7)
    ax.tick_params(axis="y",length=0)
    return fig,ax


def save(fig,name):
    fig.savefig(OUT/f"fig17{name}.pdf")
    plt.close(fig)


def draw(intervals,topics,pairs,sensitivity):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    for level,field,limits,name in [("topic","Mean topic NPMI",(0,.255),"a_npmi_intervals"),
                                    ("document","Silhouette score",(.075,.535),"b_silhouette_variability")]:
        sub = intervals[intervals.level==level].set_index("rep").loc[REPS]
        labs = [f"{label} ({n})" for label,n in zip(NAMES,sub.n)] if level=="topic" else NAMES
        fig,ax = panel(labs,field,limits)
        for i,(rep,r) in enumerate(sub.iterrows()):
            ax.hlines(i,r.low,r.high,color=REPCOL[rep],lw=1.2)
            ax.plot([r.low,r.high],[i,i],"|",color=REPCOL[rep])
            ax.plot(r.estimate,i,"o",ms=4,color=REPCOL[rep])
        save(fig,name)
    small = topics[(topics.method=="HDBSCAN") & topics.rep.isin(["pubmedbert","scibert"])]
    labs = [f"{NAMES[REPS.index(r.rep)]} · {r.cluster}" for r in small.itertuples()]
    fig,ax = panel(labs,"Individual topic NPMI",(0,.255))
    for i,r in enumerate(small.itertuples()):
        ax.plot(r.npmi,i,"o",ms=4,color=REPCOL[r.rep])
    save(fig,"c_small_partition_topics")
    labs = [f"{SHORT[r.a]} – {SHORT[r.b]}" for r in pairs.itertuples()]
    fig,ax = panel(labs,"Cohen’s d (first minus second)",(-.85,.85))
    ax.axvline(0,color=".55",lw=.7)
    for i,r in enumerate(pairs.itertuples()):
        ax.plot(r.d,i,"o",ms=4,color=REPCOL[r.a])
    save(fig,"d_effect_sizes")
    fig,ax = panel(labs,"Two-sided p-value (log scale)",(.0009,1.19))
    ax.set_xscale("log")
    ax.set_xticks([.001,.01,.05,.1,1],labels=["0.001","0.01","0.05","0.1","1"])
    ax.minorticks_off()
    ax.axvline(.05,color=".4",lw=.85,ls="--")
    for i,r in enumerate(pairs.itertuples()):
        ax.plot([r.p_raw,r.p_holm],[i,i],color=".65",lw=.8)
        ax.plot(r.p_raw,i,"o",mfc="white",mec="#0072B2",ms=5)
        ax.plot(r.p_holm,i,"D",color="#D55E00",ms=3)
    save(fig,"e_adjusted_pvalues")
    sub = sensitivity[sensitivity.method=="HDBSCAN"].set_index("rep").loc[REPS]
    fig,ax = panel(NAMES,"Mean topic NPMI",(.085,.145))
    for i,(rep,r) in enumerate(sub.iterrows()):
        ax.plot([r.skip,r.penalty],[i,i],color=REPCOL[rep],lw=1)
        ax.plot(r.skip,i,"o",ms=6,mfc="white",mec=REPCOL[rep])
        ax.plot(r.penalty,i,"D",ms=3,color=REPCOL[rep])
    save(fig,"f_npmi_convention_sensitivity")


if __name__=="__main__":
    with config_context(working_memory=96),threadpool_limits(limits=1):
        intervals,topics,pairs,sensitivity,inputs = evaluate()
        draw(intervals,topics,pairs,sensitivity)
    paths = [*inputs, Path(__file__).resolve(), *MET.glob("figure17_*.csv"),*OUT.glob("fig17?_*.pdf")]
    hashes = {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (MET/"figure17_hashes.json").write_text(json.dumps(hashes,indent=2)+"\n",encoding="utf8")
