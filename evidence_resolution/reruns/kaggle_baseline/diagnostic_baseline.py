"""Kaggle GPU replication of the documented BioBERT baseline configuration.

Records full environment metadata. No parameter changes are introduced here.
"""
import os, sys, subprocess, json, time, platform, random, hashlib
from pathlib import Path

for pkg in ["umap-learn", "hdbscan"]:
    try:
        __import__("umap" if pkg == "umap-learn" else "hdbscan")
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import numpy as np
import pandas as pd
import torch
import transformers
import sklearn
import umap
import hdbscan
import nltk
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

SEED = 42
MODEL_ID = "dmis-lab/biobert-v1.1"
MAX_LEN = 128
BATCH = 64 if torch.cuda.is_available() else 16
URL = "https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv"
OUT = Path("/kaggle/working")

def clean(text):
    if not isinstance(text, str):
        return ""
    import re
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return " ".join(t for t in text.split() if t not in STOP and len(t) > 2)

meta = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "platform": platform.platform(), "python": platform.python_version(),
    "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "transformers": transformers.__version__, "sklearn": sklearn.__version__,
    "umap": umap.__version__, "hdbscan": getattr(hdbscan, "__version__", "unknown"),
    "model_id": MODEL_ID, "max_length": MAX_LEN, "batch_size": BATCH,
    "seed": SEED, "config": "documented core BioBERT baseline",
}
print(json.dumps(meta, indent=2), flush=True)

if not (OUT / "pubmed_dataset.csv").exists():
    import urllib.request
    urllib.request.urlretrieve(URL, OUT / "pubmed_dataset.csv")
raw = pd.read_csv(OUT / "pubmed_dataset.csv")
meta["dataset_rows"] = len(raw)
meta["dataset_sha256"] = hashlib.sha256((OUT / "pubmed_dataset.csv").read_bytes()).hexdigest()
raw["Cleaned_Abstract"] = raw["Abstract"].apply(clean)
df = raw[raw["Cleaned_Abstract"].str.len() > 0].reset_index(drop=True)
print(f"corpus raw={len(raw)} cleaned={len(df)}", flush=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
emb = []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(df), BATCH):
        enc = tok(df["Cleaned_Abstract"].iloc[i:i+BATCH].tolist(), padding=True,
                  truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        out = model(**enc)
        m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
        emb.append(pooled.cpu().numpy())
X = normalize(np.vstack(emb), norm="l2")
meta["embedding_seconds"] = round(time.time() - t0, 1)
meta["embedding_shape"] = list(X.shape)
print(f"embeddings {X.shape} in {meta['embedding_seconds']}s", flush=True)

reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
E = reducer.fit_transform(X)
inert = [KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(E).inertia_ for k in range(2, 16)]
p1, p2 = np.array([2.0, inert[0]]), np.array([15.0, inert[-1]])
cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
K = int(np.argmax([abs(cross(p2 - p1, p1 - np.array([k, inert[k-2]]))) /
                   np.linalg.norm(p2 - p1) for k in range(2, 16)]) + 2)
km = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(E)
hdb = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(E)
meta["elbow_K"] = K
meta["hdbscan_clusters"] = int(len(set(hdb)) - (1 if -1 in hdb else 0))
meta["hdbscan_noise"] = int((hdb == -1).sum())
print(json.dumps({k: meta[k] for k in ["elbow_K", "hdbscan_clusters", "hdbscan_noise"]}, indent=2), flush=True)

pd.DataFrame({"PMID": df.PMID.values, "KMeans_Cluster": km,
              "HDBSCAN_Cluster": hdb, "Hierarchical_Cluster": ward}).to_csv(OUT / "cluster_assignments.csv", index=False)
pd.DataFrame({"k": list(range(2, 16)), "inertia": inert}).to_csv(OUT / "elbow_inertia.csv", index=False)
pd.DataFrame(E, columns=["UMAP1", "UMAP2"]).to_csv(OUT / "umap_embeddings.csv", index=False)
np.save(OUT / "embeddings_normalized.npy", X)

vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(df["Cleaned_Abstract"])
vocab, wf, N = vec.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def topic_npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2:
        return 0.0
    vals = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / N, wf[b] / N
            pij = B[:, a].multiply(B[:, b]).sum() / N
            vals.append(-1.0 if pij < 1e-12 else np.clip(
                np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12)), -1, 1))
    return float(np.mean(vals))

rows, topics = [], []
for method, lab in [("KMeans", km), ("HDBSCAN", hdb), ("Hierarchical", ward)]:
    mask = lab != -1
    scores = []
    sizes = pd.Series(lab[mask]).value_counts()
    for c in sorted(set(lab[mask])):
        texts = df.loc[mask & (lab == c), "Cleaned_Abstract"].values
        if len(texts) < 2:
            continue
        try:
            tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
            m = tv.fit_transform(texts)
            sc = np.asarray(m.mean(axis=0)).flatten()
            words = [tv.get_feature_names_out()[i] for i in np.argsort(-sc)[:10]]
            s = topic_npmi(words)
            scores.append(s)
            topics.append({"method": method, "cluster": int(c), "n_docs": len(texts),
                           "top10": ", ".join(words), "npmi": round(s, 4)})
        except Exception:
            pass
    rows.append({"method": method, "n_topics": int(len(set(lab[mask]))),
                 "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
                 "silhouette": round(silhouette_score(E[mask], lab[mask]), 4),
                 "davies_bouldin": round(davies_bouldin_score(E[mask], lab[mask]), 4),
                 "mean_npmi": round(float(np.mean(scores)), 4),
                 "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
                 "median_cluster_size": float(sizes.median())})
pd.DataFrame(rows).to_csv(OUT / "evaluation_metrics.csv", index=False)
pd.DataFrame(topics).to_csv(OUT / "per_topic_npmi.csv", index=False)
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False), flush=True)
print("BASELINE_DONE", flush=True)
