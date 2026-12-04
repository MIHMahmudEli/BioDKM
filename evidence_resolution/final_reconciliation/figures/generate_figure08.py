"""Rebuild topic occupancies from verified PMIDs and render seven independent panels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_figure06 import AUTH, ROOT, MET, TAGS, REPRESENTATIONS, provenance, verified

DEP = ROOT / "evidence_resolution/dependent_v1/metrics"
OUT = ROOT / "Paper/figures"
KEY = ["representation", "cluster"]
SHORT = ["DM", "CA", "CV", "NE", "ST", "HT", "AD", "PD"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]


def source_data():
    labels = provenance()
    cats = labels.unique().tolist()
    assert len(cats) == len(SHORT)
    original = pd.read_csv(DEP/"bridge_topics_authoritative.csv").set_index(KEY)
    checked = pd.read_csv(MET/"bridge_topics_verified.csv").set_index(KEY)
    pd.testing.assert_frame_equal(original.sort_index(), checked[original.columns].sort_index())
    examples = pd.read_csv(MET/"bridge_examples_verified.csv").set_index(KEY)
    norm = pd.read_csv(MET/"bridge_entropy_normalized.csv").set_index(KEY)
    pd.testing.assert_frame_equal(examples, norm[examples.columns])
    assert len(examples) == 8 and examples.index.is_unique
    occupancies, matrices, bridges, validation = [], [], [], []
    for tag in TAGS:
        base = AUTH / "kaggle_outputs" / tag
        assigned = pd.read_csv(verified(base/f"assignments_{tag}.csv")).set_index("PMID")
        pd.testing.assert_index_equal(assigned.index, labels.index)
        groups = assigned.HDBSCAN_Cluster
        assert groups.notna().all()
        retained = groups[groups != -1]
        counts = pd.crosstab(retained, labels.loc[retained.index]).reindex(columns=cats)
        sizes = counts.sum(axis=1)
        assert sizes.sum() == len(retained)
        proportions = counts.div(sizes,axis=0)
        np.testing.assert_allclose(proportions.sum(axis=1), 1)
        kw = pd.read_csv(verified(base/f"topic_keywords_{tag}.csv")).query("method == 'HDBSCAN'").set_index("cluster")
        pd.testing.assert_series_equal(kw.n_docs.sort_index(),sizes,check_names=False)
        saved = pd.read_csv(DEP/f"disease_affinity_{tag}.csv",index_col=0)
        assert list(saved.columns) == list(saved.index) == cats
        corr = proportions.corr(method="pearson")
        np.testing.assert_allclose(corr,saved,atol=1e-12,rtol=0,equal_nan=True)
        for i in cats:
            for j in cats:
                matrices.append(dict(representation=tag,row=i,column=j,n_topics=len(counts),
                                     r=corr.loc[i,j],reference=saved.loc[i,j]))
        for cluster,p in proportions.iterrows():
            size = int(sizes.loc[cluster])
            key = (tag,cluster)
            for category in cats:
                occupancies.append(dict(representation=tag,cluster=cluster,n_docs=size,category=category,
                                        count=counts.loc[cluster,category],proportion=p[category]))
            strong = p[p >= .1]
            if len(strong) < 3:
                continue
            entropy = -np.sum(p[p>0]*np.log(p[p>0]))
            t = kw.loc[cluster]
            b = original.loc[key]
            assert (size,len(strong),"; ".join(strong.index),t.top15_tfidf) == (
                b.n_docs,b.n_strong_categories,b.strong_categories,b.top15_exact_source_keywords)
            assert round(entropy,4) == b.category_entropy
            if key in examples.index:
                e = examples.loc[key]
                assert (size,len(strong),round(entropy,4),round(t.npmi,4),t.top15_tfidf) == (
                    e.n_docs_verified,e.n_strong_verified,e.entropy_verified,e.npmi,e.top15_exact)
                np.testing.assert_allclose(e.entropy_verified/np.log(8),norm.loc[key,"normalized_entropy"],atol=1e-14)
            bridges.append(dict(representation=tag,cluster=cluster,n_docs=size,strong=len(strong),
                                entropy=entropy,normalized_entropy=entropy/np.log(8),npmi=t.npmi,
                                stored_entropy=b.category_entropy,keywords=t.top15_tfidf))
        validation.append(dict(representation=tag,full=len(groups),retained=len(retained),noise=(groups==-1).sum(),
                               topics=len(counts),bridges=(proportions.ge(.1).sum(axis=1)>=3).sum(),
                               undefined_cells=corr.isna().sum().sum(),
                               max_abs_correlation_difference=(corr-saved).abs().max().max()))
    bridges = pd.DataFrame(bridges).set_index(KEY)
    assert len(bridges)==203 and bridges.index.sort_values().equals(original.index.sort_values())
    assert bridges.normalized_entropy.between(0,1).all()
    occ = pd.DataFrame(occupancies)
    selected = occ.set_index(KEY).loc[examples.index].reset_index()
    assert len(selected)==64
    matrices = pd.DataFrame(matrices)
    for name,frame in [("affinities",matrices),("occupancy",occ),("examples",selected),
                       ("bridges",bridges.reset_index()),("validation",pd.DataFrame(validation))]:
        frame.to_csv(MET/f"figure08_{name}.csv",index=False)
    return matrices,selected,bridges.reset_index(),cats


def heatmap(values,rows,name,affinity):
    fig = plt.figure(figsize=(3.55,2.40 if affinity else 3.0))
    left = .11 if affinity else .35
    ax = fig.add_axes([left,.19,.98-left,.72])
    cmap = plt.get_cmap("RdBu" if affinity else "Blues").with_extremes(bad="#cccccc")
    mesh = ax.pcolormesh(np.arange(9),np.arange(9),np.ma.masked_invalid(values),cmap=cmap,
                         vmin=-1 if affinity else 0,vmax=1,edgecolors="white",lw=.45)
    for (i,j),v in np.ndenumerate(values):
        text = "NA" if not np.isfinite(v) else (f"{v:.2f}" if affinity else f"{100*v:.1f}")
        ax.text(j+.5,i+.5,text.replace("-","−"),ha="center",va="center",
                fontsize=6.8,color="white" if abs(v)>.59 else "#141414")
    ax.set(xticks=np.arange(8)+.5,xticklabels=SHORT,yticks=np.arange(8)+.5,yticklabels=rows,ylim=(8,0))
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=2,labelsize=7)
    bar = fig.add_axes([left+.04,.115,.9-left,.033])
    cb = fig.colorbar(mesh,cax=bar,orientation="horizontal",ticks=[-1,0,1] if affinity else [0,.5,1])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    if not affinity:
        cb.set_ticklabels(["0","50","100"])
    cb.set_label("Pearson r" if affinity else "Topic documents (%)",labelpad=0)
    bar.tick_params(length=2,pad=1,labelsize=6.7)
    fig.savefig(OUT/f"fig08_{name}.pdf")
    plt.close(fig)


def draw():
    matrices,examples,bridges,cats = source_data()
    for tag in TAGS:
        mat = matrices[matrices.representation==tag].pivot(index="row",columns="column",values="r")
        heatmap(mat.loc[cats,cats].to_numpy(),SHORT,tag,True)
    names = dict(zip(TAGS,REPRESENTATIONS))
    groups = examples.groupby(KEY,sort=False)
    labels = [f"{names[t]} #{c}\n{int(g.n_docs.iloc[0]):,} docs" for (t,c),g in groups]
    heatmap(np.vstack([g.set_index("category").loc[cats,"proportion"] for _,g in groups]),labels,"examples",False)
    fig = plt.figure(figsize=(3.55,3.0))
    ax = fig.add_axes([.17,.19,.79,.65])
    for t,color,marker in zip(TAGS,COLORS,["o","D","s","^","v"]):
        g = bridges[bridges.representation==t]
        # Hollow square keeps the nearly coincident three-topic majority examples visible.
        ax.scatter(g.normalized_entropy,g.npmi,s=65 if t=="pubmedbert" else 17,marker=marker,
                   facecolors="none" if t=="pubmedbert" else color,edgecolors=color,
                   linewidths=.8,label=names[t],alpha=.88)
    ax.set(xlabel="Normalized retrieval-category entropy",ylabel="Per-topic NPMI",
           xlim=(.35,1.025))
    assert bridges.normalized_entropy.min() >= ax.get_xlim()[0]
    artifact = bridges[(bridges.representation=="tfidf") & (bridges.cluster==0)].iloc[0]
    ax.annotate("TF-IDF #0 · formatting", (artifact.normalized_entropy,artifact.npmi),
                xytext=(-7,-3),textcoords="offset points",ha="right",fontsize=7)
    ax.grid(color=".91",lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=6.8,frameon=False,
              columnspacing=.65,handlelength=1,handletextpad=.3)
    fig.savefig(OUT/"fig08_bridges.pdf")
    plt.close(fig)


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":7.5,"axes.linewidth":.6})
    draw()
