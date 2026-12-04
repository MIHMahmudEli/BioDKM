"""Matched-core and full-coverage noise ablations from the authoritative TF-IDF run.

Uses only evidence_resolution/authoritative_v1/kaggle_outputs/tfidf as the primary
source. Cleaning, NPMI basis, top-k keyword extraction and metric definitions are
identical to the pinned authoritative worker. No labels from any other lineage.
"""
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs/tfidf"
D = ROOT / "evidence_resolution/dependent_v1"
MET = D / "metrics"; MET.mkdir(parents=True, exist_ok=True)
LOG = D / "logs"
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
clean_by_row = [clean(t) for t in raw.Abstract]
keep = [i for i, d in enumerate(clean_by_row) if d]
docs = [clean_by_row[i] for i in keep]
pmids = raw.PMID.values[keep]
X = np.load(AV / "features_tfidf.npy")
E = pd.read_csv(AV / "umap_tfidf.csv")[["UMAP1", "UMAP2"]].values
A = pd.read_csv(AV / "assignments_tfidf.csv")
assert len(docs) == len(X) == len(E) == len(A) == 14064
assert np.array_equal(A.PMID.values, pmids), "PMID order mismatch"
core_lab = A.HDBSCAN_Cluster.values
core_mask = core_lab != -1
assert core_mask.sum() == 9813 and len(set(core_lab[core_mask])) == 132

bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2: return None
    vals = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / ND, wf[b] / ND
            pij = float(B[:, a].multiply(B[:, b]).sum()) / ND
            if pij < 1e-12: continue
            vals.append(float(np.clip(np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12)), -1, 1)))
    return float(np.mean(vals)) if vals else None

def eval_partition(lab, idx, scope, config):
    lab = np.asarray(lab)
    mask = lab != -1
    sizes = pd.Series(lab[mask]).value_counts()
    topic_rows = []
    for c in sorted(set(lab[mask])):
        sub = [docs[idx[i]] for i in np.where(mask & (lab == c))[0]]
        if len(sub) < 2: continue
        tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
        m = tv.fit_transform(sub)
        sc = np.asarray(m.mean(axis=0)).flatten()
        names = tv.get_feature_names_out()
        top15 = [names[i] for i in np.argsort(-sc)[:15]]
        topic_rows.append({"scope": scope, "config": config, "cluster": int(c), "n_docs": len(sub),
                           "top15_tfidf": ", ".join(top15), "npmi": npmi(top15[:10])})
    scores = [r["npmi"] for r in topic_rows if r["npmi"] is not None]
    ntop = int(len(sizes))
    sil = round(float(silhouette_score(E[idx][mask], lab[mask])), 4) if ntop > 1 else None
    db = round(float(davies_bouldin_score(E[idx][mask], lab[mask])), 4) if ntop > 1 else None
    row = {"scope": scope, "config": config, "n_docs": int(mask.sum()), "n_clusters": ntop,
           "noise_docs": int((~mask).sum()), "silhouette": sil, "davies_bouldin": db,
           "mean_npmi": round(float(np.mean(scores)), 4) if scores else None,
           "median_npmi": round(float(np.median(scores)), 4) if scores else None,
           "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
           "median_cluster_size": float(sizes.median())}
    return row, topic_rows

rows, topics, meta = [], [], []

def add(lab, idx, scope, config, note):
    r, t = eval_partition(lab, idx, scope, config)
    r["provenance"] = "authoritative_v1/tfidf (132-topic HDBSCAN partition)"
    r["note"] = note
    rows.append(r); topics.extend(t)
    print(scope, config, r["n_clusters"], r["n_docs"], r["silhouette"], r["mean_npmi"], flush=True)

# ---- matched-core: same 9,813 documents, cardinality matched K=132 ----
core_idx = np.where(core_mask)[0]
Ecore = E[core_idx]
add(core_lab[core_mask], core_idx, "matched_core", "HDBSCAN core (132 topics)",
    "reference partition on core documents")
add(KMeans(n_clusters=132, random_state=42, n_init=20).fit_predict(Ecore), core_idx,
    "matched_core", "KMeans K=132 matched cardinality", "same documents and dimensionality as HDBSCAN core")
add(AgglomerativeClustering(n_clusters=132, linkage="ward").fit_predict(Ecore), core_idx,
    "matched_core", "Ward K=132 matched cardinality", "same documents and dimensionality as HDBSCAN core")
add(KMeans(n_clusters=5, random_state=42, n_init=20).fit_predict(Ecore), core_idx,
    "matched_core", "KMeans K=5", "historical comparator on identical core subset")
add(AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(Ecore), core_idx,
    "matched_core", "Ward K=5", "historical comparator on identical core subset")

# ---- soft k-NN full coverage: assign every document to nearest core centroid ----
centroids = np.vstack([Ecore[core_lab[core_mask] == c].mean(axis=0) for c in sorted(set(core_lab[core_mask]))])
dist = np.linalg.norm(E[:, None, :] - centroids[None, :, :], axis=2)
soft = np.argmin(dist, axis=1)
add(soft, np.arange(len(docs)), "full_coverage_soft", "HDBSCAN cores + soft k-NN (nearest centroid)",
    "all 14,064 documents covered; soft labels for noise documents")

# ---- full-coverage crisp comparators ----
all_idx = np.arange(len(docs))
add(KMeans(n_clusters=132, random_state=42, n_init=20).fit_predict(E), all_idx,
    "full_coverage", "KMeans K=132", "matched topic cardinality on full corpus")
add(AgglomerativeClustering(n_clusters=132, linkage="ward").fit_predict(E), all_idx,
    "full_coverage", "Ward K=132", "matched topic cardinality on full corpus")
add(KMeans(n_clusters=5, random_state=42, n_init=20).fit_predict(E), all_idx,
    "full_coverage", "KMeans K=5", "documented macro configuration")
add(AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(E), all_idx,
    "full_coverage", "Ward K=5", "documented macro configuration")
add(core_lab, all_idx, "full_coverage", "HDBSCAN (noise retained as -1)",
    "reference showing genuine noise count; undefined silhouette on single cluster avoided")

pd.DataFrame(rows).to_csv(MET / "noise_ablation_authoritative.csv", index=False)
pd.DataFrame(topics).to_csv(MET / "noise_ablation_authoritative_per_topic.csv", index=False)
(LOG / "recompute_ablations.log").write_text(
    "source=" + str(AV) + "\ndataset_sha256=6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627\n"
    + "\n".join(f"{r['scope']}|{r['config']}|{r['n_clusters']}|{r['n_docs']}|{r['silhouette']}|{r['mean_npmi']}" for r in rows),
    encoding="utf-8")
print("ABLATIONS_DONE", flush=True)
