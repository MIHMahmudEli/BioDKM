"""Validate the saved BioBERT partitions, harmonize their scoring, and export six PDFs."""
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from nltk.corpus import stopwords
from sklearn import config_context
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.manifold import trustworthiness
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from generate_figure04 import AUTH, ROOT, verified

DEP = ROOT / "evidence_resolution/dependent_v1"
MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
BIO = AUTH / "kaggle_outputs/biobert"
DIMS = [2, 5, 10, 20, 50]
HASH = "6be8d0d07eeba43897053d0030c1c34debd70d882868389c9bbc661c0686ac9e"


def corpus():
    raw = pd.read_csv(verified(BIO/"pubmed_dataset.csv")).set_index("PMID")
    stop = set(stopwords.words("english"))
    def clean(text):
        words = re.sub(r"[^a-zA-Z\s]", " ", text.lower()).split() if isinstance(text,str) else []
        return " ".join(w for w in words if w not in stop and len(w)>2)
    docs = raw.Abstract.map(clean)
    return docs[docs.ne("")]


def topic_scores(d, labels, docs, binary, vocab):
    rows = []
    for cluster, members in labels[labels != -1].groupby(labels):
        vec = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
        tfidf = vec.fit_transform(docs.loc[members.index])
        ranking = np.argsort(-np.asarray(tfidf.mean(axis=0)).ravel())
        words = vec.get_feature_names_out()[ranking[:15]]
        ids = [vocab[w] for w in words[:10] if w in vocab]
        subset = binary[:,ids]
        joint = (subset.T @ subset).toarray() / len(docs)
        freq = np.diag(joint)
        a,b = np.triu_indices(len(ids),1)
        keep = joint[a,b] > 0
        a,b = a[keep],b[keep]
        p = joint[a,b]
        scores = np.clip(np.log(p/(freq[a]*freq[b]+1e-12)) / -np.log(p+1e-12),-1,1)
        assert len(scores)>0
        rows.append(dict(dimension=d,cluster=cluster,n_docs=len(members),keywords=", ".join(words),
                         defined_pairs=len(scores),npmi=scores.mean()))
    return pd.DataFrame(rows)


def evaluate():
    docs = corpus()
    assert len(docs) == 14064
    cv = CountVectorizer(min_df=5,max_df=.95,binary=True,stop_words="english")
    binary = cv.fit_transform(docs).tocsc()
    summary = json.loads((BIO/"summary_biobert.json").read_text())
    config = summary["config"]
    assert config["preprocessing"]=="space" and config["max_length"]==128
    sample = np.sort(np.random.RandomState(42).choice(len(docs),4000,replace=False))
    stored = pd.read_csv(DEP/"metrics/dimensionality_ablation_authoritative.csv")
    local = pd.read_csv(MET/"ablation_uniform_npmi.csv").set_index("configuration")
    points, checks, topics = [], [], []
    for d in DIMS:
        primary = d==2
        tag = "biobert" if primary else f"dim{d}"
        base = BIO if primary else DEP/f"kaggle_outputs/{tag}"
        kernel = (AUTH if primary else DEP)/"kaggle_kernels"
        pattern = "kernel_biobert_nihanshadman" if primary else f"kernel_{tag}_*"
        worker, = kernel.glob(pattern + "/diagnostic_worker.py")
        code = worker.read_text(encoding="utf8")
        for token in ['SEED = 42','n_neighbors=15, min_dist=0.1','metric="cosine", random_state=SEED',
                      'metric="euclidean"',r're.sub(r"[^a-zA-Z\s]", " ", t.lower())',
                      'w not in STOP and len(w) > 2','revision=CFG["model_revision"]']:
            assert token in code
        if primary:
            assert "min_cluster_size=30, min_samples=5" in code and "n_components=2" in code
            result = pd.read_csv(BIO/"metrics_biobert.csv").set_index("method").loc["HDBSCAN"]
            env = summary["environment"]
        else:
            meta = json.loads((base/"result.json").read_text())
            cfg = meta["cfg"]
            assert (cfg["umap_dim"],cfg["mcs"],cfg["min_samples"])==(d,30,5)
            assert all(cfg[k]==config[k] for k in ["model_id","model_revision"])
            assert meta["dataset_sha256"]==summary["dataset"]["sha256"]
            for token in ['min_cluster_size=CFG["mcs"], min_samples=CFG["min_samples"]',
                          'n_components=CFG["umap_dim"]','max_length=128','trustworthiness(X, E,']:
                assert token in code
            result = pd.read_csv(base/"result.csv").iloc[0]
            env = meta
        feature = base/f"features_{tag}.npy"
        assert hashlib.sha256(feature.read_bytes()).hexdigest()==HASH
        x = np.load(feature,mmap_mode="r")
        labels = pd.read_csv(base/f"assignments_{tag}.csv").set_index("PMID")[
            "HDBSCAN_Cluster" if primary else "Cluster"]
        pd.testing.assert_index_equal(labels.index,docs.index)
        proj = pd.read_csv(base/f"umap_{tag}.csv").to_numpy()
        assert labels.notna().all() and proj.shape==(len(docs),d) and np.isfinite(proj).all()
        ref = stored.set_index("configuration").loc["authoritative_dim2" if primary else f"dim{d}_repaired"]
        for field in ["n_topics","core_docs","silhouette","davies_bouldin","trustworthiness","mean_npmi"]:
            assert result[field]==ref[field]
        keep = labels.ne(-1)
        n = int(keep.sum())
        k = labels[keep].nunique()
        assert (n,k)==(result.core_docs,result.n_topics)
        trust = trustworthiness(x[sample],proj[sample],n_neighbors=15,metric="cosine")
        sil = silhouette_score(proj[keep],labels[keep])
        db = davies_bouldin_score(proj[keep],labels[keep])
        assert (round(sil,4),round(db,4))==(result.silhouette,result.davies_bouldin)
        t = topic_scores(d,labels,docs,binary,cv.vocabulary_)
        topics.append(t)
        mean,weighted = t.npmi.mean(),np.average(t.npmi,weights=t.n_docs)
        assert len(t)==k and t.n_docs.sum()==n
        if primary:
            assert round(trust,4)==result.trustworthiness
            archived = pd.read_csv(verified(BIO/"topic_keywords_biobert.csv"))
            archived = archived[archived.method=="HDBSCAN"].set_index("cluster")
            pd.testing.assert_series_equal(archived.n_docs.sort_index(),t.set_index("cluster").n_docs.sort_index())
            assert round(archived.npmi.mean(),4)==result.mean_npmi
            assert round(np.average(archived.npmi,weights=archived.n_docs),4)==.1166
        else:
            assert (round(mean,4),round(weighted,4))==tuple(local.loc[tag,["unweighted_npmi","document_weighted_npmi"]])
        points.append(dict(dimension=d,trustworthiness=trust,npmi=mean,weighted_npmi=weighted,
                           silhouette=sil,davies_bouldin=db,coverage=100*n/len(docs),cardinality=k,retained=n))
        checks.append(dict(dimension=d,embedding_sha256=HASH,worker=str(worker.relative_to(ROOT)),
                           model=config["model_id"],revision=config["model_revision"],input_window=128,
                           seed=42,neighbors=15,min_dist=.1,umap_metric="cosine",mcs=30,min_samples=5,
                           hdbscan_metric="euclidean",umap_version=env["umap"],hdbscan_version=env["hdbscan"],
                           local_sklearn=sklearn.__version__,local_numpy=np.__version__,topics_scored=k,
                           saved_npmi=result.mean_npmi,local_npmi=mean,local_weighted_npmi=weighted,
                           saved_trust=result.trustworthiness,saved_trust_n=4000 if primary else len(docs),
                           common_trust=trust,common_trust_n=len(sample),saved_silhouette=result.silhouette,
                           saved_db=result.davies_bouldin,noise=len(docs)-n))
    data = pd.DataFrame(points)
    data.to_csv(MET/"figure10_points.csv",index=False)
    pd.DataFrame(checks).to_csv(MET/"figure10_validation.csv",index=False)
    pd.concat(topics).to_csv(MET/"figure10_topic_scores.csv",index=False)
    return data


def draw(data):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    for letter,field,label in [
        ("a","trustworthiness","Trustworthiness (15 neighbors)"),("b","npmi","Mean per-topic NPMI"),
        ("c","silhouette","Silhouette score"),("d","davies_bouldin","Davies–Bouldin index"),
        ("e","coverage","Retained documents (%)"),("f","cardinality","Number of topics")]:
        fig = plt.figure(figsize=(3.55,1.95))
        ax = fig.add_axes([.175,.24,.79,.58])
        ax.plot(data.dimension,data[field],"D-",color="#D55E00",lw=.85,
                ms=6 if field=="npmi" else 4.5,mfc="white" if field=="npmi" else "#D55E00",
                label="Unweighted")
        if field=="npmi":
            ax.plot(data.dimension,data.weighted_npmi,"o--",color="#0072B2",lw=.85,ms=3.3,label="Document-weighted")
            ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=7)
        if field=="coverage":
            ax.set_ylim(0,100)
        ax.set(xscale="log",xlim=(1.7,58),xticks=DIMS,xticklabels=DIMS,
               xlabel="UMAP dimensions (log scale)",ylabel=label)
        ax.minorticks_off()
        ax.tick_params(labelsize=7)
        ax.grid(axis="y",lw=.5,color=".88")
        ax.set_axisbelow(True)
        fig.savefig(ROOT/f"Paper/figures/fig10{letter}_{field}.pdf")
        plt.close(fig)


if __name__=="__main__":
    with config_context(working_memory=96), threadpool_limits(limits=1):
        draw(evaluate())
