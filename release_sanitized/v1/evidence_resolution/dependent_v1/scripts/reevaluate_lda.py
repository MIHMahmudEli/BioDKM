"""LDA reevaluation under the authoritative downstream protocol.

Reference: authoritative_v1/tfidf (132-topic HDBSCAN). LDA n_components=132 so
cardinality is matched; document-topic distributions are L2-normalized and passed
through the identical 2-D cosine UMAP -> KMeans/HDBSCAN/Ward evaluation.
"""
import re, json
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness
import umap, hdbscan

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
D = ROOT / "evidence_resolution/dependent_v1"
OUT = D / "comparator_outputs/lda"; OUT.mkdir(parents=True, exist_ok=True)
MET = D / "metrics"
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
docs = [d for d in (clean(t) for t in raw.Abstract) if d]
pmids = raw.PMID.values[[i for i, t in enumerate(raw.Abstract) if clean(t)]]
assert len(docs) == 14064

cv = CountVectorizer(min_df=5, max_df=0.95, stop_words="english")
C = cv.fit_transform(docs)
lda = LatentDirichletAllocation(n_components=132, random_state=42, max_iter=20,
                                learning_method="batch", evaluate_every=-1)
t0 = __import__("time").perf_counter()
theta = lda.fit_transform(C)
fit_s = __import__("time").perf_counter() - t0
X = normalize(theta, norm="l2")
np.save(OUT / "features_lda.npy", X)
names = cv.get_feature_names_out()
topics = []
for i, comp in enumerate(lda.components_):
    top15 = [names[j] for j in np.argsort(-comp)[:15]]
    topics.append({"topic": i, "top15_lda": ", ".join(top15)})
pd.DataFrame(topics).to_csv(OUT / "lda_topic_keywords.csv", index=False)

red = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
E = red.fit_transform(X)
pd.DataFrame(E, columns=["UMAP1", "UMAP2"]).to_csv(OUT / "umap_lda.csv", index=False)
rng = np.random.RandomState(42)
si = np.sort(rng.choice(len(X), 4000, replace=False))
T = float(trustworthiness(X[si], E[si], n_neighbors=15, metric="cosine"))

# NPMI basis identical to authoritative worker
bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]
def npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2: return None
    vals = []
    for i in range(len(ids)):
        for j in range(i+1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a]/ND, wf[b]/ND
            pij = float(B[:, a].multiply(B[:, b]).sum())/ND
            if pij < 1e-12: continue
            vals.append(float(np.clip(np.log(pij/(pi*pj+1e-12))/(-np.log(pij+1e-12)), -1, 1)))
    return float(np.mean(vals)) if vals else None

rows, kwrows = [], []
assign = {"PMID": pmids}
for method, lab in [("KMeans", KMeans(n_clusters=5, random_state=42, n_init=20).fit_predict(E)),
                    ("HDBSCAN", hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)),
                    ("Hierarchical", AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(E))]:
    assign[method] = lab
    mask = lab != -1
    sizes = pd.Series(lab[mask]).value_counts()
    for c in sorted(set(lab[mask])):
        sub = [docs[i] for i in np.where(mask & (lab == c))[0]]
        if len(sub) < 2: continue
        tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
        m = tv.fit_transform(sub); sc = np.asarray(m.mean(axis=0)).flatten()
        names2 = tv.get_feature_names_out()
        top15 = [names2[i] for i in np.argsort(-sc)[:15]]
        kwrows.append({"method": method, "cluster": int(c), "n_docs": len(sub),
                       "top15_tfidf": ", ".join(top15), "npmi": npmi(top15[:10])})
    scores = [r["npmi"] for r in kwrows if r["method"] == method and r["npmi"] is not None]
    rows.append({"representation": "LDA", "method": method, "n_topics": int(len(sizes)),
                 "core_docs": int(mask.sum()), "noise_pct": round(100*float((~mask).mean()), 2),
                 "silhouette": round(float(silhouette_score(E[mask], lab[mask])), 4),
                 "davies_bouldin": round(float(davies_bouldin_score(E[mask], lab[mask])), 4),
                 "trustworthiness": round(T, 4),
                 "mean_npmi": round(float(np.mean(scores)), 4) if scores else None})
pd.DataFrame(assign).to_csv(OUT / "assignments_lda.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "metrics_lda.csv", index=False)
pd.DataFrame(kwrows).to_csv(OUT / "topic_keywords_lda.csv", index=False)
json.dump({"representation": "LDA", "n_components": 132, "random_state": 42, "max_iter": 20,
           "fit_seconds": round(fit_s, 2), "feature_shape": list(X.shape),
           "downstream": "identical to authoritative_v1", "source": str(ROOT / "data/pubmed_dataset.csv")},
          open(OUT / "config_lda.json", "w"), indent=2)
print("LDA_DONE", pd.DataFrame(rows).to_string(index=False))
