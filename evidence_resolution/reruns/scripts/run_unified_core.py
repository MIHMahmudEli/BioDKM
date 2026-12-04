"""Unified core pipeline rerun: genuine embeddings -> assignments -> coherence -> topics.

Output root: evidence_resolution/reruns/unified_core/
No original artifact is modified.
"""
import os, json, random, platform, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import nltk

for _ in range(3):
    try:
        if len(nltk.corpus.stopwords.words("english")) > 0:
            break
    except LookupError:
        nltk.download("stopwords", quiet=True)

import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
import umap
import hdbscan

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "evidence_resolution" / "reruns" / "unified_core"
(OUT / "tfidf").mkdir(parents=True, exist_ok=True)
(OUT / "biobert").mkdir(parents=True, exist_ok=True)
CFG = ROOT / "evidence_resolution" / "reruns" / "config"

STOP = set(nltk.corpus.stopwords.words("english"))
SEED = 42
BATCH = 32
MODEL_ID = "dmis-lab/biobert-v1.1"
MAX_LEN = 128

def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return " ".join(t for t in text.split() if t not in STOP and len(t) > 2)

import re
raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
raw_hash = hashlib.sha256((ROOT / "data/pubmed_dataset.csv").read_bytes()).hexdigest()
raw["Cleaned_Abstract"] = raw["Abstract"].apply(clean)
df = raw[raw["Cleaned_Abstract"].str.len() > 0].reset_index(drop=True)
print(f"corpus raw={len(raw)} cleaned={len(df)} hash={raw_hash[:16]}", flush=True)

meta = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "python": platform.python_version(), "platform": platform.platform(),
    "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "n_threads": torch.get_num_threads(),
    "numpy": np.__version__, "pandas": pd.__version__,
    "umap": umap.__version__, "hdbscan": __import__("importlib.metadata", fromlist=["version"]).version("hdbscan"),
    "transformers": __import__("transformers").__version__,
    "sklearn": __import__("sklearn").__version__,
    "dataset_sha256": raw_hash, "seed": SEED, "model_id": MODEL_ID,
    "max_length": MAX_LEN, "batch_size": BATCH,
    "preprocessing": "lowercase; regex [^a-zA-Z\\s] -> space; NLTK English stopwords; len(token)>2; whitespace split; drop empty",
    "tfidf": {"max_features": 5000, "min_df": 5, "max_df": 0.9, "norm": "l2", "stop_words": "english"},
    "umap": {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": SEED},
    "elbow": {"k_range": [2, 15], "n_init": 10, "random_state": SEED},
    "kmeans": {"n_init": 20, "random_state": SEED},
    "hdbscan": {"min_cluster_size": 30, "min_samples": 5, "metric": "euclidean"},
    "hierarchical": {"linkage": "ward"},
    "topic_extraction": {"count_max_features": 500, "count_min_df": 2,
                          "tfidf_max_features": 200, "tfidf_min_df": 1, "top_terms": 15},
    "npmi": {"top_terms": 10, "count_min_df": 5, "count_max_df": 0.95,
             "binary": True, "epsilon": 1e-12, "clip": [-1, 1]},
}
CFG.mkdir(parents=True, exist_ok=True)
(CFG / "unified_core_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

# Binary DTM for NPMI (shared by both streams)
npmi_vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = npmi_vec.fit_transform(df["Cleaned_Abstract"])
npmi_vocab = npmi_vec.vocabulary_
word_dfreq = np.asarray(B.sum(axis=0)).flatten()
N_DOCS = B.shape[0]

def topic_npmi(words):
    idx = [npmi_vocab[w] for w in words if w in npmi_vocab]
    if len(idx) < 2:
        return 0.0
    s = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = idx[i], idx[j]
            pi, pj = word_dfreq[a] / N_DOCS, word_dfreq[b] / N_DOCS
            pij = B[:, a].multiply(B[:, b]).sum() / N_DOCS
            if pij < 1e-12:
                s.append(-1.0)
            else:
                v = np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12))
                s.append(float(np.clip(v, -1, 1)))
    return float(np.mean(s))

def topic_words(texts, n=15, mode="tfidf"):
    if mode == "count":
        v = CountVectorizer(max_features=500, min_df=2, stop_words="english")
        m = v.fit_transform(texts)
        sc = np.asarray(m.sum(axis=0)).flatten()
    else:
        v = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
        m = v.fit_transform(texts)
        sc = np.asarray(m.mean(axis=0)).flatten()
    names = v.get_feature_names_out()
    return [names[i] for i in np.argsort(-sc)[:n]]

def run_stream(name, X, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / "features_normalized.npy", X if isinstance(X, np.ndarray) else X.toarray())
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
    E = reducer.fit_transform(X.toarray() if hasattr(X, "toarray") else X)
    pd.DataFrame(E, columns=["UMAP1", "UMAP2"]).to_csv(outdir / "umap_embeddings.csv", index=False)
    inert = []
    for k in range(2, 16):
        inert.append(KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(E).inertia_)
    pd.DataFrame({"k": list(range(2, 16)), "inertia": inert}).to_csv(outdir / "elbow_inertia.csv", index=False)
    p1 = np.array([2.0, inert[0]])
    p2 = np.array([15.0, inert[-1]])
    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    distances = [abs(cross2(p2 - p1, p1 - np.array([k, inert[k - 2]]))) /
                 np.linalg.norm(p2 - p1) for k in range(2, 16)]
    K = int(np.argmax(distances) + 2)
    print(f"{name}: elbow K={K}", flush=True)
    km = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(E)
    hdb = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
    ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(E)
    assign = pd.DataFrame({"PMID": df.PMID.values, "KMeans_Cluster": km,
                           "HDBSCAN_Cluster": hdb, "Hierarchical_Cluster": ward})
    assign.to_csv(outdir / "cluster_assignments.csv", index=False)

    rows, topics = [], []
    for method, lab in [("KMeans", km), ("HDBSCAN", hdb), ("Hierarchical", ward)]:
        mask = lab != -1
        n_k = int(len(set(lab[mask])))
        sil = silhouette_score(E[mask], lab[mask])
        db = davies_bouldin_score(E[mask], lab[mask])
        scores = []
        sizes = pd.Series(lab[mask]).value_counts()
        for c in sorted(set(lab[mask])):
            texts = df.loc[mask & (lab == c), "Cleaned_Abstract"].values
            if len(texts) < 2:
                continue
            tw = topic_words(texts, 15, "tfidf")
            t10 = topic_words(texts, 10, "tfidf")
            score = topic_npmi(t10)
            scores.append(score)
            topics.append({"method": method, "cluster": int(c), "n_docs": int(len(texts)),
                           "top15_tfidf": ", ".join(tw), "top10_npmi_words": ", ".join(t10),
                           "npmi": round(score, 4),
                           "label": " & ".join(w.title() for w in tw[:2])})
        rows.append({"method": method, "n_topics": n_k, "core_docs": int(mask.sum()),
                     "noise_docs": int((~mask).sum()),
                     "silhouette": round(sil, 4), "davies_bouldin": round(db, 4),
                     "mean_npmi": round(float(np.mean(scores)), 4),
                     "median_npmi": round(float(np.median(scores)), 4),
                     "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
                     "median_cluster_size": float(sizes.median())})
    pd.DataFrame(rows).to_csv(outdir / "evaluation_metrics.csv", index=False)
    pd.DataFrame(topics).to_csv(outdir / "per_topic_npmi.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    return assign, E

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# TF-IDF stream (resume if already completed in an earlier interrupted run)
if (OUT / "tfidf/evaluation_metrics.csv").exists() and (OUT / "tfidf/features_normalized.npy").exists():
    tf_assign = pd.read_csv(OUT / "tfidf/cluster_assignments.csv")
    tf_E = pd.read_csv(OUT / "tfidf/umap_embeddings.csv")[["UMAP1", "UMAP2"]].values
    print("TF-IDF stream resumed from existing genuine outputs", flush=True)
else:
    tfv = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.9, stop_words="english")
    Xtf = normalize(tfv.fit_transform(df["Cleaned_Abstract"]), norm="l2")
    tf_assign, tf_E = run_stream("TF-IDF", Xtf, OUT / "tfidf")

# BioBERT stream
print("Loading BioBERT model...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID)
model.eval()
device = torch.device(meta["device"])
model.to(device)
emb = []
texts = df["Cleaned_Abstract"].tolist()
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i+BATCH], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        emb.append(pooled.cpu().numpy())
    Xbb = normalize(np.vstack(emb), norm="l2")
print(f"BioBERT embedding time {time.time()-t0:.1f}s shape={Xbb.shape}", flush=True)
np.save(OUT / "biobert" / "embeddings_normalized.npy", Xbb)
bb_assign, bb_E = run_stream("BioBERT", Xbb, OUT / "biobert")
print("UNIFIED_CORE_DONE", flush=True)
