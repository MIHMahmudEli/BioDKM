"""Genuine staged scalability measurement on Kaggle Tesla T4.

For each corpus size N, independently time: (1) BioBERT feature extraction,
(2) 2-D cosine UMAP projection, (3) HDBSCAN clustering. No estimated timings,
no extrapolation. All three stages are measured on the same documented settings.
"""
import json, re, time, hashlib, random, platform
from pathlib import Path
import numpy as np, pandas as pd
import torch, umap, hdbscan, nltk
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score

SEED = 42
DS_HASH = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
ROOT = Path("/kaggle/working")
SIZES = [1000, 2000, 5000, 10000, 14064]
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

env = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "platform": platform.platform(), "python": platform.python_version(),
       "torch": torch.__version__, "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "transformers": __import__("transformers").__version__, "umap": umap.__version__,
       "hdbscan": __import__("importlib.metadata", fromlist=["version"]).version("hdbscan"),
       "sizes": SIZES, "model_id": "dmis-lab/biobert-v1.1",
       "model_revision": "551ca18efd7f052c8dfa0b01c94c2a8e68bc5488",
       "umap_params": {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": SEED},
       "hdbscan_params": {"min_cluster_size": 30, "min_samples": 5, "metric": "euclidean"}}
print(json.dumps(env, indent=2, default=str), flush=True)

DATA = Path("/kaggle/input/biodkm-data/pubmed_dataset.csv")
if not DATA.exists():
    import urllib.request
    DATA = ROOT / "pubmed_dataset.csv"
    urllib.request.urlretrieve("https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv", DATA)
assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DS_HASH
raw = pd.read_csv(DATA)

def clean(t):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

docs = [d for d in (clean(t) for t in raw.Abstract) if d]
tok = AutoTokenizer.from_pretrained(env["model_id"], revision=env["model_revision"])
model = AutoModel.from_pretrained(env["model_id"], revision=env["model_revision"]).to(
    torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()

rows = []
for N in SIZES:
    sub = docs[:N]
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    t0 = time.perf_counter(); emb = []
    with torch.no_grad():
        for i in range(0, N, 32):
            enc = tok(sub[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
            out = model(**enc)
            m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            emb.append(((out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
    X = normalize(np.vstack(emb), norm="l2")
    feat_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    red = umap.UMAP(**env["umap_params"])
    E = red.fit_transform(X)
    umap_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    lab = hdbscan.HDBSCAN(**env["hdbscan_params"]).fit_predict(E)
    hdb_s = time.perf_counter() - t0

    mask = lab != -1
    ntop = int(len(set(lab[mask])))
    sil = round(float(silhouette_score(E[mask], lab[mask])), 4) if ntop > 1 else None
    rows.append({"N": N, "feature_seconds": round(feat_s, 2), "umap_seconds": round(umap_s, 2),
                 "hdbscan_seconds": round(hdb_s, 2), "total_seconds": round(feat_s + umap_s + hdb_s, 2),
                 "n_topics": ntop, "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
                 "silhouette": sil})
    print(json.dumps(rows[-1]), flush=True)

pd.DataFrame(rows).to_csv(ROOT / "scalability_timings.csv", index=False)
(ROOT / "scalability_metadata.json").write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")
print("SCALABILITY_DONE", flush=True)
