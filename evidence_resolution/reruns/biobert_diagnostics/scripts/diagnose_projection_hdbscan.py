"""Controlled diagnostics on the genuine unified BioBERT embeddings.

Factors: UMAP dimensionality, UMAP seed, HDBSCAN min_cluster_size/min_samples.
One factor at a time relative to the documented baseline; all outcomes retained.
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score, davies_bouldin_score
import umap, hdbscan

try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "evidence_resolution" / "reruns"
D = BASE / "biobert_diagnostics"
X = np.load(BASE / "unified_core/biobert/embeddings_normalized.npy")
raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
def clean(t):
    t = str(t).lower(); t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
texts = raw.Abstract.apply(clean).values
texts = texts[[len(t) > 0 for t in texts]]

vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(texts)
vocab, wf, N = vec.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def topic_npmi(words):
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

def evaluate(name, E, labels, extra):
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        return {"config": name, "status": "FAILED_DEGENERATE", "n_topics": int(len(set(labels[mask]))),
                "noise_pct": round(100 * (~mask).mean(), 2), **extra}
    sizes = pd.Series(labels[mask]).value_counts()
    scores = []
    for c in sorted(set(labels[mask])):
        docs = texts[mask & (labels == c)]
        if len(docs) < 2:
            continue
        try:
            tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
            m = tv.fit_transform(docs)
            sc = np.asarray(m.mean(axis=0)).flatten()
            words = [tv.get_feature_names_out()[i] for i in np.argsort(-sc)[:10]]
            scores.append(topic_npmi(words))
        except Exception:
            pass
    return {"config": name, "status": "OK", "n_topics": int(len(set(labels[mask]))),
            "core_docs": int(mask.sum()), "noise_pct": round(100 * (~mask).mean(), 2),
            "min_cluster_size_obs": int(sizes.min()), "max_cluster_size_obs": int(sizes.max()),
            "median_cluster_size_obs": float(sizes.median()),
            "silhouette": round(silhouette_score(E[mask], labels[mask]), 4),
            "davies_bouldin": round(davies_bouldin_score(E[mask], labels[mask]), 4),
            "mean_npmi": round(float(np.mean(scores)), 4) if scores else None,
            "median_npmi": round(float(np.median(scores)), 4) if scores else None, **extra}

# Embedding geometry / anisotropy
idx = np.random.default_rng(42).choice(len(X), 5000, replace=False)
S = X[idx]
G = S @ S.T
off = G[np.triu_indices_from(G, 1)]
eig = np.linalg.eigvalsh(np.cov(S.T))[::-1]
geom = pd.DataFrame([{
    "mean_pairwise_cosine": float(off.mean()), "std_pairwise_cosine": float(off.std()),
    "p05": float(np.percentile(off, 5)), "p95": float(np.percentile(off, 95)),
    "mean_vector_cosine_to_global": float(np.mean(S @ S.mean(0) / (np.linalg.norm(S, axis=1) * np.linalg.norm(S.mean(0))))),
    "top_eigenvalue_share": float(eig[0] / eig.sum()), "effective_rank": float(np.exp(-np.sum((eig / eig.sum()) * np.log(eig / eig.sum() + 1e-12)))),
    "source": "unified BioBERT embeddings, 5000 sampled documents",
}])
geom.to_csv(D / "metrics/embedding_geometry.csv", index=False)

OUTFILE = D / "metrics/projection_hdbscan_diagnostics.csv"
if OUTFILE.exists():
    existing = pd.read_csv(OUTFILE)
    done = set(existing["config"].astype(str))
    rows = existing.to_dict("records")
else:
    done, rows = set(), []
def record(row):
    if row["config"] in done:
        return
    rows.append(row)
    done.add(row["config"])
    pd.DataFrame(rows).to_csv(OUTFILE, index=False)

# Stage A: UMAP dimensionality and seed with fixed HDBSCAN (30,5)
for dim in [2, 5, 10, 20, 50]:
    for seed in [42, 101, 202]:
        red = umap.UMAP(n_components=dim, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed)
        E = red.fit_transform(X)
        T = trustworthiness(X, E, n_neighbors=15, metric="cosine")
        lab = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
        record(evaluate(f"UMAP_dim{dim}_seed{seed}_hdb30_5", E[:, :2] if dim > 2 else E,
                        lab, {"factor": "umap_dim_seed", "umap_dim": dim, "umap_seed": seed,
                              "trustworthiness": round(T, 4), "mcs": 30, "minsamples": 5}))

# Stage B: HDBSCAN grid on baseline UMAP (dim2, seed42)
red = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
Ebase = red.fit_transform(X)
for mcs in [10, 15, 20, 30, 50, 75, 100]:
    for ms in [2, 5, 10]:
        lab = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean").fit_predict(Ebase)
        record(evaluate(f"UMAP2_s42_hdb{mcs}_{ms}", Ebase, lab,
                        {"factor": "hdbscan_grid", "umap_dim": 2, "umap_seed": 42,
                         "trustworthiness": round(trustworthiness(X, Ebase, n_neighbors=15, metric="cosine"), 4),
                         "mcs": mcs, "minsamples": ms}))

pd.DataFrame(rows).to_csv(D / "metrics/projection_hdbscan_diagnostics.csv", index=False)
print(geom.to_string(index=False))
print(pd.DataFrame(rows)[["config", "status", "n_topics", "noise_pct", "silhouette", "davies_bouldin", "mean_npmi", "trustworthiness"]].to_string(index=False))
