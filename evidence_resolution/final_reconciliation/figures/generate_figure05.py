"""Verify the Figure 5 inputs, write plotted data, and export six single-axis PDFs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / "evidence_resolution"
A = E / "authoritative_v1"
D = E / "dependent_v1"
M = E / "final_reconciliation/metrics"
OUT = ROOT / "Paper/figures"
NAMES = dict(tfidf="TF-IDF", biobert="BioBERT", pubmedbert="PubMedBERT",
             scibert="SciBERT", minilm="Sentence-MiniLM", lda="LDA-derived", bertopic="BERTopic",
             native="Native LDA")
COLORS = dict(zip(NAMES, ["#0072B2","#D55E00","#009E73","#CC79A7","#56B4E9",
                           "#624487","#373737","#65482c"]))
MARKERS = {"native":"*", "bertopic":"s"}


def source_data():
    macro = pd.read_csv(M/"section42_macro_rows.csv")
    micro = pd.read_csv(M/"section42_micro_rows.csv")
    core = pd.read_csv(A/"metrics/authoritative_core_metrics.csv")
    native = pd.read_csv(M/"native_lda_topic_coherence.csv").set_index("topic")
    comparators = D/"comparator_outputs"
    native_terms = pd.read_csv(comparators/"lda/lda_topic_keywords.csv").set_index("topic")
    assert native.index.is_unique and native.index.equals(native_terms.index)
    assert len(native) == 132 and native.npmi.notna().all()
    macros, micros, results, checks = [], [], [], []
    corpus = None
    for tag, name in NAMES.items():
        if tag == "native":
            results.append(dict(tag=tag, name=name, n_topics=len(native), npmi=native.npmi.mean(),
                                basis="native topic terms"))
            continue
        primary = tag not in ("lda", "bertopic")
        method = "BERTopic(c-TF-IDF)" if tag == "bertopic" else "HDBSCAN"
        folder = A/"kaggle_outputs"/tag if primary else comparators/("bertopic_local" if tag=="bertopic" else tag)
        metric = pd.read_csv(folder/f"metrics_{tag}.csv").set_index("method").loc[method]
        kw = pd.read_csv(folder/f"topic_keywords_{tag}.csv")
        assign = pd.read_csv(folder/f"assignments_{tag}.csv").set_index("PMID")
        assert len(assign)==14064 and assign.index.is_unique and assign.notna().all().all()
        if corpus is None:
            corpus = assign.index
        assert assign.index.sort_values().equals(corpus.sort_values())
        column = "HDBSCAN_Cluster" if primary else ("Topic" if tag=="bertopic" else "HDBSCAN")
        sizes = assign.loc[assign[column]!=-1,column].value_counts().sort_index()
        topics = (kw[kw.method==method] if "method" in kw else kw).set_index("cluster").sort_index()
        assert sizes.index.equals(topics.index) and np.array_equal(sizes,topics.n_docs)
        assert topics.npmi.notna().all() and len(topics)==metric.n_topics and sizes.sum()==metric.core_docs
        mean = topics.npmi.mean()
        assert round(mean,4)==metric.mean_npmi
        xy = pd.read_csv(folder/f"umap_{tag}.csv")[["UMAP1","UMAP2"]].to_numpy()
        labels = assign[column].to_numpy()
        keep = labels != -1
        with config_context(working_memory=96), threadpool_limits(limits=1):
            sil = silhouette_score(xy[keep],labels[keep])
            db = davies_bouldin_score(xy[keep],labels[keep])
        assert round(sil,4)==metric.silhouette and round(db,4)==metric.davies_bouldin
        checks.append(dict(tag=tag,topic_rows=len(topics),unique_pmids=len(assign),
                           retained=sizes.sum(),recomputed_npmi=mean,stored_npmi=metric.mean_npmi,
                           recomputed_silhouette=sil,stored_silhouette=metric.silhouette,
                           recomputed_db=db,stored_db=metric.davies_bouldin))
        results.append(dict(tag=tag,name=name,n_topics=len(sizes),npmi=mean,basis="document clusters",
                            retained=sizes.sum(),total=len(assign),coverage=100*sizes.sum()/len(assign),
                            silhouette=metric.silhouette,db=metric.davies_bouldin))
        if not primary:
            continue
        aggregate = core[(core.tag==tag)&(core.method==method)].iloc[0]
        fields = ["mean_npmi","core_docs","n_topics","silhouette","davies_bouldin"]
        assert metric[fields].equals(aggregate[fields])
        km = kw[kw.method=="KMeans"].set_index("cluster")
        for selection, ids, candidates, src, output in [
            ("largest KMeans", [km.n_docs.idxmax()], macro, km, macros),
            ("highest NPMI or majority", sorted({topics.npmi.idxmax(), *sizes[sizes>sizes.sum()/2].index}),
             micro, topics, micros)]:
            for cluster in ids:
                r = src.loc[cluster]
                check = candidates[(candidates.representation==name)&(candidates.cluster==cluster)].iloc[0]
                words = r.top15_tfidf.split(", ")
                count = 5 if output is macros else 8
                assert ", ".join(words[:count]) == (check.top5_exact if count==5 else check.top8_exact)
                assert check.auto_label==r.topic_label and check.n_docs==r.n_docs and check.npmi==round(r.npmi,4)
                if count==5:
                    assert r.n_docs==assign.KMeans_Cluster.value_counts().max()==(assign.KMeans_Cluster==cluster).sum()
                output.append(dict(tag=tag,representation=name,cluster=cluster,n_docs=r.n_docs,
                                   selection=selection,auto_label=r.topic_label,npmi=r.npmi,
                                   keywords=", ".join(words[:5 if count==5 else 3])))
    frames = [pd.DataFrame(rows) for rows in [macros,micros,results]]
    assert [len(f) for f in frames]==[5,7,8]
    for f, filename in zip(frames,["macro","micro","comparisons"]):
        f.to_csv(M/f"figure05_{filename}.csv",index=False)
    pd.DataFrame(checks).to_csv(M/"figure05_validation.csv",index=False)
    return frames


def canvas(rect, width=3.55):
    fig = plt.figure(figsize=(width,2.65))
    return fig.add_axes(rect)


def save(ax, name):
    ax.figure.savefig(OUT/f"fig05_{name}.pdf")
    plt.close(ax.figure)


def macro_panel(data):
    ax = canvas([.31,.31,.67,.65])
    terms = list(dict.fromkeys(w for line in data.keywords for w in line.split(", ")))
    for i, row in enumerate(data.itertuples()):
        for rank, word in enumerate(row.keywords.split(", "),1):
            j = terms.index(word)
            ax.plot(j,i,"s",ms=9,color=COLORS[row.tag],alpha=.20)
            ax.text(j,i,str(rank),ha="center",va="center",fontsize=7)
    ax.set(xticks=range(len(terms)),xticklabels=terms,yticks=range(len(data)),
           yticklabels=[f"{r.representation} #{r.cluster}\n{r.n_docs:,} docs" for r in data.itertuples()],
           xlim=(-.55,len(terms)-.45),ylim=(len(data)-.5,-.5))
    ax.tick_params(axis="x",labelrotation=90,length=0)
    ax.tick_params(axis="y",length=0)
    for y in np.arange(.5,4,1):
        ax.axhline(y,color=".9",lw=.5)
    save(ax,"macro")


def micro_panel(data):
    ax = canvas([.46,.17,.50,.80])
    for i,r in enumerate(data.itertuples()):
        ax.plot(r.npmi,i,"D",ms=5,color=COLORS[r.tag])
    ax.set(yticks=range(len(data)),yticklabels=[
        f"{r.representation} #{r.cluster} · {r.n_docs:,}\n{r.keywords}" for r in data.itertuples()],
        ylim=(len(data)-.5,-.5),xlim=(0,.43),xticks=[0,.1,.2,.3,.4],xlabel="Per-topic NPMI")
    ax.tick_params(axis="y",length=0,labelsize=6.8)
    ax.grid(axis="x",color=".91",lw=.5)
    ax.set_axisbelow(True)
    save(ax,"micro")


def coherence_panel(data):
    ax = canvas([.17,.17,.80,.78])
    offsets = dict(tfidf=(-2,-10),biobert=(2,-11),minilm=(-2,12),scibert=(6,4),
                   pubmedbert=(6,-4),lda=(-7,-3),bertopic=(6,0),native=(-6,0))
    for r in data.itertuples():
        ax.plot(r.n_topics,r.npmi,marker=MARKERS.get(r.tag,"D"),color=COLORS[r.tag],
                ms=8 if r.tag=="native" else 5)
        dx,dy = offsets[r.tag]
        ax.annotate(r.name,(r.n_topics,r.npmi),xytext=(dx,dy),textcoords="offset points",
                    ha="right" if dx<0 else "left",va="center",fontsize=7)
    ax.set(xlabel="Number of topics", ylabel="Unweighted mean NPMI",
           xlim=(-4,145),xticks=[3,50,85,132],ylim=(0,.28))
    ax.grid(axis="y",color=".9",lw=.5)
    ax.set_axisbelow(True)
    save(ax,"coherence")


def geometry_panels(data):
    rows = data[data.basis=="document clusters"]
    for key,label,width,left,limits,ticks in [
        ("silhouette","Silhouette ↑",1.70,.52,(0,.6),[0,.3,.6]),
        ("db","DB ↓",.90,.08,(.4,.8),[.4,.6,.8]),
        ("coverage","Coverage (%) ↑",.95,.07,(-2,108),[0,50,100])]:
        ax = canvas([left,.17,1-left-.08,.78],width)
        for i,r in enumerate(rows.itertuples()):
            ax.plot(getattr(r,key),i,marker=MARKERS.get(r.tag,"D"),ms=5,color=COLORS[r.tag])
        ax.set(ylim=(6.5,-.5),yticks=range(7),yticklabels=rows.name if key=="silhouette" else [],
               xlim=limits,xticks=ticks,xlabel=label)
        ax.tick_params(axis="y",length=0,pad=2)
        ax.grid(axis="y",color=".89",lw=.5)
        ax.set_axisbelow(True)
        save(ax,key)


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7.3, "pdf.fonttype":42,
                         "axes.linewidth":.65, "xtick.labelsize":7, "ytick.labelsize":7})
    macro,micro,metrics = source_data()
    macro_panel(macro)
    micro_panel(micro)
    coherence_panel(metrics)
    geometry_panels(metrics)
