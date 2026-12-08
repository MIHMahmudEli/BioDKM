"""GPU repair of the four incomplete dimensionality diagnostics.

Same embedding/projection/clustering logic as kaggle_grid_v2, with the projection
and assignment saves fixed for arbitrary UMAP dimensionality. All artifacts are
PMID-keyed and the full configuration is embedded by the push script.
"""
import os, sys, json, re, time, hashlib, random, platform
from pathlib import Path
import numpy as np, pandas as pd
import torch, umap, hdbscan, nltk
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness

CFG = CFG = {'name': 'dim20', 'umap_dim': 20, 'mcs': 30, 'min_samples': 5, 'model_id': 'dmis-lab/biobert-v1.1', 'model_revision': '551ca18efd7f052c8dfa0b01c94c2a8e68bc5488'}
SEED = 42
DS_HASH = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
ROOT = Path("/kaggle/working")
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
       "cfg": CFG}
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

clean_by_row = [clean(t) for t in raw.Abstract]
keep = [i for i, d in enumerate(clean_by_row) if d]
docs = [clean_by_row[i] for i in keep]
pmids = raw.PMID.values[keep]

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(CFG["model_id"], revision=CFG["model_revision"])
model = AutoModel.from_pretrained(CFG["model_id"], revision=CFG["model_revision"]).to(
    torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()
t0 = time.time(); emb = []
with torch.no_grad():
    for i in range(0, len(docs), 32):
        enc = tok(docs[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
        out = model(**enc)
        m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        emb.append(((out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
X = normalize(np.vstack(emb), norm="l2")
env["embedding_seconds"] = round(time.time() - t0, 1)

red = umap.UMAP(n_components=CFG["umap_dim"], n_neighbors=15, min_dist=0.1,
                metric="cosine", random_state=SEED)
E = red.fit_transform(X)
T = float(trustworthiness(X, E, n_neighbors=15, metric="cosine"))
lab = hdbscan.HDBSCAN(min_cluster_size=CFG["mcs"], min_samples=CFG["min_samples"],
                      metric="euclidean").fit_predict(E)
mask = lab != -1
sizes = pd.Series(lab[mask]).value_counts()
vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(docs)
vocab, wf, ND = vec.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def topic_npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2:
        return None
    vals = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / ND, wf[b] / ND
            pij = float(B[:, a].multiply(B[:, b]).sum()) / ND
            if pij < 1e-12:
                continue
            vals.append(float(np.clip(np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12)), -1, 1)))
    return float(np.mean(vals)) if vals else None

scores = []
for c in sorted(set(lab[mask])):
    sub = [docs[i] for i in np.where(mask & (lab == c))[0]]
    if len(sub) < 2:
        continue
    tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
    m = tv.fit_transform(sub)
    sc = np.asarray(m.mean(axis=0)).flatten()
    names = tv.get_feature_names_out()
    top15 = [names[i] for i in np.argsort(-sc)[:15]]
    s = topic_npmi(top15[:10])
    if s is not None:
        scores.append(s)

tag = CFG["name"]
np.save(ROOT / f"features_{tag}.npy", X)
pd.DataFrame(E, columns=[f"D{i+1}" for i in range(CFG["umap_dim"])]).to_csv(
    ROOT / f"umap_{tag}.csv", index=False)
pd.DataFrame({"PMID": pmids, "Cluster": lab}).to_csv(ROOT / f"assignments_{tag}.csv", index=False)
result = {"tag": tag, **env, "dataset_sha256": DS_HASH, "dataset_rows": len(raw),
          "n_topics": int(len(sizes)), "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
          "noise_pct": round(100 * float((~mask).mean()), 2),
          "min_cluster_size_obs": int(sizes.min()) if len(sizes) else None,
          "max_cluster_size_obs": int(sizes.max()) if len(sizes) else None,
          "median_cluster_size_obs": float(sizes.median()) if len(sizes) else None,
          "silhouette": round(float(silhouette_score(E[mask], lab[mask])), 4) if len(set(lab[mask])) > 1 else None,
          "davies_bouldin": round(float(davies_bouldin_score(E[mask], lab[mask])), 4) if len(set(lab[mask])) > 1 else None,
          "trustworthiness": round(T, 4),
          "mean_npmi": round(float(np.mean(scores)), 4) if scores else None}
pd.DataFrame([{k: v for k, v in result.items() if k != "cfg"}]).to_csv(ROOT / "result.csv", index=False)
safe = json.loads(json.dumps(result, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
(ROOT / "result.json").write_text(json.dumps(safe, indent=2), encoding="utf-8")
print(json.dumps({k: safe[k] for k in ["tag", "n_topics", "silhouette", "trustworthiness", "mean_npmi"]}, indent=2), flush=True)
print("DIM_REPAIR_DONE", flush=True)
