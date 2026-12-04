"""Parameterized BioBERT-HDBSCAN diagnostic worker for Kaggle GPU accounts."""
import json, re, time, random, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch, transformers, sklearn, umap, hdbscan, nltk
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness

try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

ROOT = Path("/kaggle/working")
cfg = {'name': 'cleaned512', 'mode': 'cleaned', 'max_length': 512, 'umap_dim': 2, 'umap_seed': 42, 'mcs': 30, 'min_samples': 5}
SEED = int(cfg.get("umap_seed", 42))
MODEL_ID = "dmis-lab/biobert-v1.1"
DATA_PATH = Path("/kaggle/input/biodkm-data/pubmed_dataset.csv")

meta = {
    "worker": cfg["name"], "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "platform": platform.platform(), "python": platform.python_version(),
    "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "transformers": transformers.__version__, "sklearn": sklearn.__version__,
    "umap": umap.__version__, "hdbscan": getattr(hdbscan, "__version__", "unknown"),
    "config": cfg,
}
print(json.dumps(meta, indent=2), flush=True)

def clean(t):
    t = str(t).lower(); t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

DATASET_PATH = DATA_PATH
if not DATASET_PATH.exists():
    import urllib.request
    DATASET_PATH = ROOT / "pubmed_dataset.csv"
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv",
        DATASET_PATH)
raw = pd.read_csv(DATASET_PATH)
meta["dataset_rows"] = len(raw)
meta["dataset_path"] = str(DATASET_PATH)
meta["dataset_sha256"] = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
if cfg["mode"] == "raw":
    docs = raw.Abstract.astype(str).tolist()
    doc_pmids = raw.PMID.values
else:
    clean_by_row = [clean(t) for t in raw.Abstract]
    keep = [i for i, d in enumerate(clean_by_row) if len(d) > 0]
    docs = [clean_by_row[i] for i in keep]
    doc_pmids = raw.PMID.values[keep]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
lens = []
for i in range(0, len(docs), 500):
    enc = tok(docs[i:i+500], padding=False, truncation=False, add_special_tokens=True)
    lens.extend([len(x) for x in enc["input_ids"]])
lens = np.array(lens)
trunc = {"n_docs": len(lens), "mean_tokens": float(lens.mean()), "median_tokens": float(np.median(lens)),
         "pct_exceeding_window": round(100 * (lens > cfg["max_length"]).mean(), 2)}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
t0 = time.time()
emb = []
with torch.no_grad():
    for i in range(0, len(docs), 32):
        enc = tok(docs[i:i+32], padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="pt").to(device)
        out = model(**enc)
        m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
        emb.append(pooled.cpu().numpy())
X = normalize(np.vstack(emb), norm="l2")
meta["embedding_seconds"] = round(time.time() - t0, 1)
meta["embedding_shape"] = list(X.shape)

red = umap.UMAP(n_components=cfg["umap_dim"], n_neighbors=15, min_dist=0.1,
                metric="cosine", random_state=SEED)
E = red.fit_transform(X)
T = trustworthiness(X, E, n_neighbors=15, metric="cosine")
lab = hdbscan.HDBSCAN(min_cluster_size=cfg["mcs"], min_samples=cfg["min_samples"],
                      metric="euclidean").fit_predict(E)
mask = lab != -1
sizes = pd.Series(lab[mask]).value_counts()

clean_by_row = [clean(t) for t in raw.Abstract]
clean_docs = [d for d in clean_by_row if len(d) > 0]
vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(clean_docs)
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

scores = []
for c in sorted(set(lab[mask])):
    sub = [clean_by_row[i] for i in np.where(mask & (lab == c))[0] if clean_by_row[i]]
    if len(sub) < 2:
        continue
    tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
    m = tv.fit_transform(sub)
    sc = np.asarray(m.mean(axis=0)).flatten()
    words = [tv.get_feature_names_out()[i] for i in np.argsort(-sc)[:10]]
    scores.append(topic_npmi(words))

result = {
    **meta, "truncation": trunc,
    "n_topics": int(len(set(lab[mask]))), "core_docs": int(mask.sum()),
    "noise_docs": int((~mask).sum()), "noise_pct": round(100 * (~mask).mean(), 2),
    "min_cluster_size_obs": int(sizes.min()) if len(sizes) else None,
    "max_cluster_size_obs": int(sizes.max()) if len(sizes) else None,
    "median_cluster_size_obs": float(sizes.median()) if len(sizes) else None,
    "silhouette": round(silhouette_score(E[mask], lab[mask]), 4) if len(set(lab[mask])) > 1 else None,
    "davies_bouldin": round(davies_bouldin_score(E[mask], lab[mask]), 4) if len(set(lab[mask])) > 1 else None,
    "trustworthiness": round(T, 4),
    "mean_npmi": round(float(np.mean(scores)), 4) if scores else None,
    "median_npmi": round(float(np.median(scores)), 4) if scores else None,
}
safe = json.loads(json.dumps(result, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
(ROOT / "result.json").write_text(json.dumps(safe, indent=2), encoding="utf-8")
pd.DataFrame([safe]).to_csv(ROOT / "result.csv", index=False)
np.save(ROOT / "embeddings.npy", X)
pd.DataFrame(E, columns=["D1", "D2"]).to_csv(ROOT / "projection.csv", index=False)
pd.DataFrame({"PMID": doc_pmids, "Cluster": lab}).to_csv(ROOT / "assignments.csv", index=False)
print(json.dumps({k: result[k] for k in ["worker", "gpu_name", "n_topics", "noise_pct", "silhouette", "davies_bouldin", "mean_npmi", "trustworthiness"]}, indent=2), flush=True)
print("WORKER_DONE", flush=True)
