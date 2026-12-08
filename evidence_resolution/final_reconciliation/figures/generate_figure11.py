"""Verify the ten distinct noise-ablation partitions; export four independent panels."""
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from generate_figure10 import AUTH, DEP, MET, ROOT, corpus, topic_scores, verified

KEY = ["scope", "config"]
STYLE = {"HDBSCAN": ("#D55E00", "D"), "KMeans": ("#0072B2", "o"), "Ward": ("#009E73", "^")}


def evaluate():
    docs = corpus()
    base = AUTH/"kaggle_outputs/tfidf"
    a = pd.read_csv(verified(base/"assignments_tfidf.csv")).set_index("PMID")
    pd.testing.assert_index_equal(docs.index,a.index)
    xy = pd.read_csv(verified(base/"umap_tfidf.csv")).set_axis(a.index)
    keyed = pd.read_csv(MET/"figure04_pmid_umap_tfidf.csv").set_index("PMID")
    pd.testing.assert_frame_equal(xy,keyed,check_exact=True)
    core = a.HDBSCAN_Cluster.ne(-1)
    assert a.index.is_unique and len(a)==14064 and core.sum()==9813
    centers = xy[core].groupby(a.loc[core,"HDBSCAN_Cluster"]).mean()
    distance = np.linalg.norm(xy.to_numpy()[:,None,:]-centers.to_numpy()[None,:,:],axis=2)
    nearest = pd.Series(centers.index.to_numpy()[distance.argmin(axis=1)],index=a.index)
    cv = CountVectorizer(min_df=5,max_df=.95,binary=True,stop_words="english")
    binary = cv.fit_transform(docs).tocsc()
    ref = pd.read_csv(DEP/"metrics/noise_ablation_authoritative.csv").set_index(KEY)
    topics = pd.read_csv(DEP/"metrics/noise_ablation_authoritative_per_topic.csv").set_index(KEY)
    weighted = pd.read_csv(MET/"noise_ablation_weighted_npmi.csv").set_index(KEY)
    baseline = ("matched_core","HDBSCAN core (132 topics)")
    alias = ("full_coverage","HDBSCAN (noise retained as -1)")
    assert ref.index.is_unique and len(ref)==11 and ref.loc[alias,"noise_docs"]==4251
    pd.testing.assert_frame_equal(topics.loc[alias].reset_index(drop=True),topics.loc[baseline].reset_index(drop=True))
    for field in ["n_docs","n_clusters","silhouette","davies_bouldin","mean_npmi"]:
        assert ref.loc[alias,field]==ref.loc[baseline,field]
    pd.testing.assert_series_equal(weighted.loc[alias],weighted.loc[baseline],check_names=False)
    points, checks = [], []
    memberships = pd.DataFrame(index=a.index)
    for i,((scope,name),r) in enumerate(ref.drop(index=alias).iterrows()):
        coords = xy[core] if scope=="matched_core" else xy
        k = int(r.n_clusters)
        if name.startswith("KMeans"):
            alg = "KMeans"
            lab = KMeans(n_clusters=k,random_state=42,n_init=20).fit_predict(coords)
        elif name.startswith("Ward"):
            alg = "Ward"
            lab = AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(coords)
        else:
            alg = "HDBSCAN"
            lab = a.loc[core,"HDBSCAN_Cluster"] if scope=="matched_core" else nearest
        labels = pd.Series(np.asarray(lab),index=coords.index)
        assert len(labels)==r.n_docs and labels.nunique()==k and (labels>=0).all()
        memberships[f"row_{i+1:02}"] = labels.astype("Int64")
        sil = silhouette_score(coords,labels)
        db = davies_bouldin_score(coords,labels)
        assert (round(sil,4),round(db,4))==(r.silhouette,r.davies_bouldin)
        recomputed = topic_scores(2,labels,docs,binary,cv.vocabulary_).set_index("cluster").sort_index()
        source = topics.loc[(scope,name)].set_index("cluster").sort_index()
        pd.testing.assert_series_equal(recomputed.n_docs,source.n_docs)
        assert np.array_equal(recomputed.keywords,source.top15_tfidf)
        np.testing.assert_allclose(recomputed.npmi,source.npmi,rtol=0,atol=1e-12)
        mean = source.npmi.mean()
        wmean = np.average(source.npmi,weights=source.n_docs)
        w = weighted.loc[(scope,name)]
        assert (len(source),source.n_docs.sum(),round(mean,4),round(wmean,4))==(
            w.n_topics,w.n_docs,w.unweighted_npmi,w.document_weighted_npmi)
        assert round(mean,4)==r.mean_npmi
        display_name = "Hard nearest HDBSCAN core centroid (all documents)" if scope=="full_coverage_soft" else name
        points.append(dict(row=i+1,scope="identical_core" if scope=="matched_core" else "full_corpus",
                           config=display_name,source_scope=scope,source_config=name,algorithm=alg,n_docs=len(labels),
                           n_topics=k,silhouette=sil,davies_bouldin=db,npmi=mean,weighted_npmi=wmean))
        checks.append(dict(row=i+1,pmid_sha256=hashlib.sha256(labels.index.to_numpy("<i8").tobytes()).hexdigest(),
                           saved_silhouette=r.silhouette,saved_db=r.davies_bouldin,saved_npmi=w.unweighted_npmi,
                           saved_weighted_npmi=w.document_weighted_npmi,
                           max_topic_npmi_error=(recomputed.npmi-source.npmi).abs().max(),
                           changed_core_labels=(nearest[core]!=a.HDBSCAN_Cluster[core]).sum()
                           if scope=="full_coverage_soft" else None,
                           ari_to_primary_full_k5=adjusted_rand_score(
                               a.KMeans_Cluster if alg=="KMeans" else a.Hierarchical_Cluster,labels)
                           if len(labels)==len(a) and k==5 else None))
    points = pd.DataFrame(points)
    points.to_csv(MET/"figure11_points.csv",index=False)
    memberships.to_csv(MET/"figure11_assignments.csv")
    pd.DataFrame(checks).to_csv(MET/"figure11_validation.csv",index=False)
    return points


def draw(data):
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8,"axes.linewidth":.65})
    ys = [1,2,3,5.5,6.5,9,10,11,12,13]
    for letter,field,label in [("a","silhouette","Silhouette score"),("b","davies_bouldin","Davies–Bouldin index"),
                               ("c","npmi","Unweighted mean NPMI"),("d","weighted_npmi","Document-weighted mean NPMI")]:
        fig = plt.figure(figsize=(3.55,2.95))
        ax = fig.add_axes([.34,.17,.62,.80])
        names = []
        for y,r in zip(ys,data.itertuples()):
            color,marker = STYLE[r.algorithm]
            ax.plot(getattr(r,field),y,marker,color=color,ms=4.6)
            names.append("Core centroids · 132" if r.source_scope=="full_coverage_soft" else f"{r.algorithm} · {r.n_topics}")
        ax.set(yticks=ys,yticklabels=names,ylim=(13.7,-.6),xlabel=label)
        ax.tick_params(axis="y",length=0,labelsize=7,pad=4)
        ax.tick_params(axis="x",labelsize=7)
        for y,title in [(0,"Identical core · 132 topics"),(4.5,"Identical core · 5 topics"),(8,"Full corpus · all assigned")]:
            ax.axhspan(y-.45,y+.45,color="#ecf0f2",zorder=0)
            ax.text(.03,y,title,transform=ax.get_yaxis_transform(),va="center",fontsize=7,weight="bold")
        ax.grid(axis="x",color=".9",lw=.5)
        ax.set_axisbelow(True)
        ax.margins(x=.12)
        fig.savefig(ROOT/f"Paper/figures/fig11{letter}_{field}.pdf")
        plt.close(fig)


if __name__=="__main__":
    with config_context(working_memory=96),threadpool_limits(limits=1):
        draw(evaluate())
