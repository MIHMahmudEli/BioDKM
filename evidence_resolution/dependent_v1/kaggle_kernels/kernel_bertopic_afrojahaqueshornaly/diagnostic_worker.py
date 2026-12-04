"""Genuine BERTopic reevaluation on Kaggle T4 under the pinned downstream protocol."""
import subprocess, sys, json, re, time, hashlib
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bertopic==0.17.3"], check=False)
from pathlib import Path
import numpy as np, pandas as pd, nltk, umap, hdbscan
import torch, transformers
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness
from bertopic import BERTopic

ROOT = Path("/kaggle/working")
DS_HASH = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))
DATA = Path("/kaggle/input/biodkm-data/pubmed_dataset.csv")
if not DATA.exists():
    import urllib.request
    DATA = ROOT / "pubmed_dataset.csv"
    urllib.request.urlretrieve("https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv", DATA)
assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DS_HASH
raw = pd.read_csv(DATA)
def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
keep = [i for i, t in enumerate(raw.Abstract) if clean(t)]
docs = [clean(raw.Abstract.iloc[i]) for i in keep]
pmids = raw.PMID.values[keep]
assert len(docs) == 14064

MODEL = "dmis-lab/biobert-v1.1"; REV = "551ca18efd7f052c8dfa0b01c94c2a8e68bc5488"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModel.from_pretrained(MODEL, revision=REV).to(
    torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()
t0 = time.perf_counter(); emb = []
with torch.no_grad():
    for i in range(0, len(docs), 32):
        e = tok(docs[i:i+32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
        out = model(**e)
        m = e["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        emb.append(((out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
X = normalize(np.vstack(emb), norm="l2")
feat_s = time.perf_counter() - t0

umap_model = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
hdb_model = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean")
vec_model = CountVectorizer(stop_words="english", min_df=5, max_df=0.95, lowercase=True)
tm = BERTopic(embedding_model=None, umap_model=umap_model, hdbscan_model=hdb_model,
              vectorizer_model=vec_model, nr_topics=None, verbose=False, calculate_probabilities=False)
topics, probs = tm.fit_transform(docs, X)
E = np.asarray(tm.reduced_embeddings_)
lab = np.asarray(topics)
mask = lab != -1
sizes = pd.Series(lab[mask]).value_counts()
sil = round(float(silhouette_score(E[mask], lab[mask])), 4) if len(sizes) > 1 else None
db = round(float(davies_bouldin_score(E[mask], lab[mask])), 4) if len(sizes) > 1 else None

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

kwrows = []
for c in sorted(set(lab[mask])):
    entry = tm.get_topic(int(c)) or []
    words = [w for w, _ in entry[:15]]
    kwrows.append({"cluster": int(c), "n_docs": int((lab == c).sum()),
                   "top15_cTFIDF": ", ".join(words), "npmi": npmi(words[:10])})
scores = [r["npmi"] for r in kwrows if r["npmi"] is not None]
T = float(trustworthiness(X[:4000], E[:4000], n_neighbors=15, metric="cosine"))

np.save(ROOT / "features_bertopic.npy", X)
pd.DataFrame(E, columns=["UMAP1", "UMAP2"]).to_csv(ROOT / "umap_bertopic.csv", index=False)
pd.DataFrame({"PMID": pmids, "Topic": lab}).to_csv(ROOT / "assignments_bertopic.csv", index=False)
pd.DataFrame(kwrows).to_csv(ROOT / "topic_keywords_bertopic.csv", index=False)
metrics = {"representation": "BERTopic", "method": "BERTopic(c-TF-IDF)", "n_topics": int(len(sizes)),
           "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
           "noise_pct": round(100*float((~mask).mean()), 2),
           "silhouette": sil, "davies_bouldin": db, "trustworthiness": round(T, 4),
           "mean_npmi": round(float(np.mean(scores)), 4) if scores else None}
pd.DataFrame([metrics]).to_csv(ROOT / "metrics_bertopic.csv", index=False)
cfg = {"bertopic": "0.17.3", "model_id": MODEL, "model_revision": REV,
       "umap": {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "random_state": 42},
       "hdbscan": {"min_cluster_size": 30, "min_samples": 5, "metric": "euclidean"},
       "vectorizer": {"stop_words": "english", "min_df": 5, "max_df": 0.95},
       "nr_topics": None, "feature_seconds": round(feat_s, 2),
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "umap": umap.__version__, "hdbscan": __import__("importlib.metadata", fromlist=["version"]).version("hdbscan")}}
(ROOT / "config_bertopic.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
print(json.dumps(metrics, indent=2, default=str), flush=True)
print("BERTOPIC_DONE", flush=True)
