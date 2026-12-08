"""Corrected matched-core noise ablation using the unified genuine TF-IDF run.

Reads unified_core/tfidf features, UMAP embeddings and HDBSCAN assignments.
Uses true core indices for document-label alignment. No original artifact is modified.
"""
import json, re, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors

for _ in range(3):
    try:
        STOP = set(nltk.corpus.stopwords.words("english"))
        break
    except LookupError:
        nltk.download("stopwords", quiet=True)

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "evidence_resolution" / "reruns"
CORE = BASE / "unified_core" / "tfidf"
OUT = BASE / "noise_ablation"
OUT.mkdir(parents=True, exist_ok=True)

def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return " ".join(t for t in text.split() if t not in STOP and len(t) > 2)

raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
raw["Cleaned_Abstract"] = raw["Abstract"].apply(clean)
df = raw[raw["Cleaned_Abstract"].str.len() > 0].reset_index(drop=True)
X = np.load(CORE / "features_normalized.npy")
E = pd.read_csv(CORE / "umap_embeddings.csv")[["UMAP1", "UMAP2"]].values
assign = pd.read_csv(CORE / "cluster_assignments.csv")
hdb = assign.HDBSCAN_Cluster.values
core_mask = hdb != -1
core_idx = np.where(core_mask)[0]
n_k = len(set(hdb[core_mask]))
print(f"unified core={core_mask.sum()} noise={(~core_mask).sum()} clusters={n_k}", flush=True)

vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(df["Cleaned_Abstract"])
vocab = vec.vocabulary_
wf = np.asarray(B.sum(axis=0)).flatten()
N = B.shape[0]

def npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2:
        return 0.0
    out = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / N, wf[b] / N
            pij = B[:, a].multiply(B[:, b]).sum() / N
            out.append(-1.0 if pij < 1e-12 else np.clip(
                np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12)), -1, 1))
    return float(np.mean(out))

def cluster_npmi(full_labels, indices):
    docs = df["Cleaned_Abstract"].iloc[indices].values
    labs = np.asarray(full_labels)[indices]
    scores = []
    for c in sorted(set(labs)):
        if c == -1:
            continue
        subset = docs[labs == c]
        if len(subset) < 2:
            continue
        try:
            tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
            m = tv.fit_transform(subset)
            sc = np.asarray(m.mean(axis=0)).flatten()
            words = [tv.get_feature_names_out()[i] for i in np.argsort(-sc)[:10]]
            scores.append(npmi(words))
        except Exception:
            pass
    return float(np.mean(scores)) if scores else 0.0

Xcore = E[core_mask]
km_match = KMeans(n_clusters=n_k, random_state=42, n_init=20).fit_predict(Xcore)
km5 = KMeans(n_clusters=5, random_state=42, n_init=20).fit_predict(Xcore)
ward5 = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(Xcore)
local_idx = np.arange(len(Xcore))

# Soft k-NN assignment of noise documents to majority core label (k=5)
soft = hdb.copy()
nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(Xcore)
_, neigh = nn.kneighbors(E[~core_mask])
for j, nidx in enumerate(neigh):
    soft[np.where(~core_mask)[0][j]] = pd.Series(hdb[core_idx[nidx]]).mode()[0]

configs = [
    ("HDBSCAN core", hdb, core_idx, hdb[core_mask]),
    (f"KMeans matched K={n_k}", km_match, local_idx, km_match),
    ("KMeans K=5", km5, local_idx, km5),
    ("Hierarchical Ward K=5", ward5, local_idx, ward5),
    ("Full HDBSCAN + soft k-NN", soft, np.arange(len(df)), soft),
]
rows = []
for name, full_labels, idx, core_labels in configs:
    rows.append({
        "configuration": name, "n_documents": int(len(idx)),
        "n_clusters": int(len(set(np.asarray(full_labels)[idx]))),
        "silhouette": round(silhouette_score(Xcore if len(idx) == len(Xcore) else E, core_labels), 4)
        if len(idx) == len(Xcore) else None,
        "davies_bouldin": round(davies_bouldin_score(Xcore if len(idx) == len(Xcore) else E, core_labels), 4)
        if len(idx) == len(Xcore) else None,
        "npmi_corrected": round(cluster_npmi(full_labels, idx), 4),
    })
res = pd.DataFrame(rows)
res.to_csv(OUT / "matched_core_ablation_corrected.csv", index=False)
(OUT / "config.json").write_text(json.dumps({
    "source": "evidence_resolution/reruns/unified_core/tfidf",
    "core_mask_from_unified_HDBSCAN": True,
    "true_core_indices": True,
    "soft_knn_k": 5,
    "npmi": {"min_df": 5, "max_df": 0.95, "binary": True, "top_terms": 10,
             "epsilon": 1e-12, "clip": [-1, 1]},
}, indent=2), encoding="utf-8")
print(res.to_string(index=False), flush=True)
