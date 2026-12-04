"""Genuine staged scalability measurement for one representation.

Three repetitions at five predefined corpus sizes. Fresh feature extraction on
every repetition (no cached embeddings). Pinned versions/revisions/seed/batch,
documented warm-up and CUDA synchronisation, stage timings and peak memory.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import time, json, re, hashlib, platform, resource, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import torch
torch.set_num_threads(1); torch.set_num_interop_threads(1)
import umap, hdbscan, nltk
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

CFG = CFG = {'name': 'pubmedbert', 'model_id': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract', 'model_revision': 'd673b8835373c6fa116d6d8006b33d48734e305d'}
ROOT = Path("/kaggle/working")
SIZES = [1000, 2000, 5000, 10000, 14064]
REPEATS = 3
SEED = 42
BATCH = 32
DS_HASH = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

DATA = Path("/kaggle/input/biodkm-data/pubmed_dataset.csv")
if not DATA.exists():
    import urllib.request
    DATA = ROOT / "pubmed_dataset.csv"
    urllib.request.urlretrieve("https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv", DATA)
assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DS_HASH
raw = pd.read_csv(DATA)
docs = [d for d in (clean(t) for t in raw.Abstract) if d]
pmids = raw.PMID.values[[i for i,t in enumerate(raw.Abstract) if clean(t)]]
assert len(docs) == 14064

env = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "platform": platform.platform(), "python": platform.python_version(),
       "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
       "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "transformers": __import__("transformers").__version__,
       "sklearn": __import__("sklearn").__version__, "umap": umap.__version__,
       "hdbscan": __import__("importlib.metadata",fromlist=["version"]).version("hdbscan"),
       "numpy": np.__version__, "omp_threads": 1, "mkl_threads": 1,
       "torch_threads": torch.get_num_threads(), "seed": SEED, "batch_size": BATCH,
       "sizes": SIZES, "repeats": REPEATS,
       "model_id": CFG["model_id"], "model_revision": CFG["model_revision"],
       "sync": "torch.cuda.synchronize() before and after each timed GPU stage",
       "warmup": "one 32-document forward pass (transformer) / 100-document fit (TF-IDF), untimed",
       "memory": "torch.cuda.max_memory_allocated() per run; process-level ru_maxrss (cumulative)",
       "subset": "RandomState(42).choice(14064, N, replace=False), sorted; identical across representations and repeats"}
print(json.dumps(env, indent=2, default=str), flush=True)
(ROOT / "metadata.json").write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")

model = tok = None
load_s = warm_s = 0.0
if CFG["name"] != "tfidf":
    from transformers import AutoTokenizer, AutoModel
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(CFG["model_id"], revision=CFG["model_revision"])
    model = AutoModel.from_pretrained(CFG["model_id"], revision=CFG["model_revision"]).to(
        torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

rows = []
for rep in range(REPEATS):
    for N in SIZES:
        idx = np.sort(np.random.RandomState(SEED).choice(14064, N, replace=False))
        sub = [docs[i] for i in idx]
        sub_pm = pmids[idx]
        if CFG["name"] == "tfidf":
            t0 = time.perf_counter()
            vec = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.9, stop_words="english")
            tiny = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.9, stop_words="english")
            tiny.fit(sub[:100])
            warm_s = time.perf_counter() - t0
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            X = normalize(vec.fit_transform(sub), norm="l2").toarray()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            feat_s = time.perf_counter() - t0
            peak_gpu = 0.0
        else:
            if torch.cuda.is_available():
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            e = tok(sub[:BATCH], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
            with torch.no_grad(): model(**e)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            warm_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            emb = []
            with torch.no_grad():
                for i in range(0, N, BATCH):
                    e = tok(sub[i:i+BATCH], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
                    out = model(**e)
                    m = e["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                    emb.append(((out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
            X = normalize(np.vstack(emb), norm="l2")
            if torch.cuda.is_available(): torch.cuda.synchronize()
            feat_s = time.perf_counter() - t0
            peak_gpu = float(torch.cuda.max_memory_allocated()) / (1024**2) if torch.cuda.is_available() else 0.0

        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        E = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                      metric="cosine", random_state=SEED).fit_transform(X)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        umap_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        lab_h = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
        hdb_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        lab_k = KMeans(n_clusters=5, random_state=SEED, n_init=20).fit_predict(E)
        km_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        lab_w = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(E)
        ward_s = time.perf_counter() - t0

        mask = lab_h != -1
        core = int(mask.sum())
        topics = int(len(set(lab_h[mask])))
        rows.append({"representation": CFG["name"], "N": N, "repeat": rep + 1,
                     "model_load_seconds": round(load_s, 2), "warmup_seconds": round(warm_s, 2),
                     "feature_seconds": round(feat_s, 2), "umap_seconds": round(umap_s, 2),
                     "hdbscan_seconds": round(hdb_s, 3), "kmeans_seconds": round(km_s, 3),
                     "ward_seconds": round(ward_s, 3),
                     "total_seconds": round(feat_s + umap_s + hdb_s, 2),
                     "throughput_docs_per_s": round(N / (feat_s + umap_s + hdb_s), 1),
                     "peak_gpu_mb": round(peak_gpu, 1),
                     "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     "n_topics": topics, "core_docs": core,
                     "coverage_pct": round(100 * core / N, 2)})
        pd.DataFrame({"PMID": sub_pm, "HDBSCAN": lab_h, "KMeans": lab_k, "Ward": lab_w}).to_csv(
            ROOT / f"assign_{CFG['name']}_{N}_{rep+1}.csv", index=False)
        print(json.dumps(rows[-1]), flush=True)

pd.DataFrame(rows).to_csv(ROOT / "result.csv", index=False)
print("SCALABILITY_V2_DONE", flush=True)
