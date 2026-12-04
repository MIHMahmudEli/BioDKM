"""Final authoritative BioDKM core worker (pinned environment, one representation).

Every setting is embedded by the push script via CFG = {'name': 'pubmedbert', 'representation': 'BioBERT', 'preprocessing': 'space', 'model_id': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract', 'model_revision': 'd673b8835373c6fa116d6d8006b33d48734e305d', 'max_length': 128}. No configuration
is chosen at runtime. The script records exact package versions, pins model
revisions, verifies the dataset hash, and writes a complete artifact bundle.
"""
import json, re, time, hashlib, platform, importlib.metadata as imeta
from pathlib import Path
import numpy as np
import pandas as pd

import torch, transformers, sklearn, umap, hdbscan, nltk
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness

CFG = CFG = {'name': 'pubmedbert', 'representation': 'BioBERT', 'preprocessing': 'space', 'model_id': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract', 'model_revision': 'd673b8835373c6fa116d6d8006b33d48734e305d', 'max_length': 128}
SEED = 42
DS_HASH = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
K_PRIMARY = 5

try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

def v(name):
    try:
        return imeta.version(name)
    except Exception:
        return "unknown"

env = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "platform": platform.platform(), "python": platform.python_version(),
    "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "transformers": transformers.__version__, "sklearn": sklearn.__version__,
    "umap": umap.__version__, "hdbscan": v("hdbscan"), "nltk": nltk.__version__,
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": v("scipy"),
    "cfg": CFG,
}
for key, expected in [("transformers", "5.20.2"), ("sklearn", "1.6.1"), ("umap", "0.5.12")]:
    assert env[key] == expected, f"{key}={env[key]} != {expected}"
assert env["torch"].startswith("2.11.0"), env["torch"]
print(json.dumps(env, indent=2, default=str), flush=True)

ROOT = Path("/kaggle/working")
DATASET_PATH = Path("/kaggle/input/biodkm-data/pubmed_dataset.csv")
if not DATASET_PATH.exists():
    import urllib.request
    DATASET_PATH = ROOT / "pubmed_dataset.csv"
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/MohsinElis/pubmed-disease-mapping/resolve/main/pubmed_dataset.csv",
        DATASET_PATH)
h = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
assert h == DS_HASH, f"dataset hash mismatch {h}"
raw = pd.read_csv(DATASET_PATH)
assert list(raw.columns) == ["PMID", "Title", "Abstract"]
assert len(raw) == 14065 and raw.PMID.nunique() == 14065

def clean(t):
    if not isinstance(t, str):
        return ""
    if CFG.get("preprocessing") == "delete":
        t = re.sub(r"[^a-zA-Z\s]", "", t.lower())  # original-notebook variant
    else:
        t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())  # documented core variant
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

clean_by_row = [clean(t) for t in raw.Abstract]
keep = [i for i, d in enumerate(clean_by_row) if len(d) > 0]
docs = [clean_by_row[i] for i in keep]
pmids = raw.PMID.values[keep]
assert len(docs) == 14064, len(docs)

# ---- representation ----
trunc = {}
if CFG["representation"] == "TF-IDF":
    vec = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.9, stop_words="english")
    X = normalize(vec.fit_transform(docs), norm="l2")
    Xs = np.asarray(X.todense())
    trunc = {"window": None, "pct_exceeding": None, "mean_tokens": None, "median_tokens": None}
else:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(CFG["model_id"], revision=CFG["model_revision"])
    model = AutoModel.from_pretrained(CFG["model_id"], revision=CFG["model_revision"]).to(
        torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()
    lens = []
    for i in range(0, len(docs), 500):
        enc = tok(docs[i:i+500], padding=False, truncation=False, add_special_tokens=True)
        lens.extend([len(x) for x in enc["input_ids"]])
    lens = np.asarray(lens)
    trunc = {"window": CFG["max_length"], "pct_exceeding": round(100 * float((lens > CFG["max_length"]).mean()), 2),
             "mean_tokens": round(float(lens.mean()), 2), "median_tokens": float(np.median(lens)),
             "max_tokens": int(lens.max())}
    t0 = time.time(); emb = []
    with torch.no_grad():
        for i in range(0, len(docs), 32):
            enc = tok(docs[i:i+32], padding=True, truncation=True,
                      max_length=CFG["max_length"], return_tensors="pt").to(model.device)
            out = model(**enc)
            m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
            emb.append(pooled.cpu().numpy())
    Xs = normalize(np.vstack(emb), norm="l2")
    env["embedding_seconds"] = round(time.time() - t0, 1)
env["feature_shape"] = list(Xs.shape)

# ---- documented downstream: 2D cosine UMAP -> KMeans/HDBSCAN/Hierarchical ----
red = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
E = red.fit_transform(Xs)

# Deterministic 4000-doc subsample keeps trustworthiness comparable and fast.
rng = np.random.RandomState(SEED)
sub_idx = np.sort(rng.choice(len(Xs), size=min(4000, len(Xs)), replace=False))
T = float(trustworthiness(Xs[sub_idx], E[sub_idx], n_neighbors=15, metric="cosine"))
env["trustworthiness_subsample"] = int(len(sub_idx))

K = K_PRIMARY
km = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(E)
hdb = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(E)

# ---- NPMI basis shared across representations ----
bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2:
        return None  # undefined, not zero
    out = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / ND, wf[b] / ND
            pij = float(B[:, a].multiply(B[:, b]).sum()) / ND
            if pij < 1e-12:
                continue
            out.append(float(np.clip(np.log(pij / (pi * pj + 1e-12)) / (-np.log(pij + 1e-12)), -1, 1)))
    return float(np.mean(out)) if out else None

metric_rows, topic_rows, size_rows = [], [], []
for method, lab in [("KMeans", km), ("HDBSCAN", hdb), ("Hierarchical", ward)]:
    mask = lab != -1
    sizes = pd.Series(lab[mask]).value_counts().sort_index()
    for c, n in sizes.items():
        size_rows.append({"method": method, "cluster": int(c), "n_docs": int(n),
                          "share_of_core": round(int(n) / int(mask.sum()), 6)})
        sub = [docs[i] for i in np.where(mask & (lab == c))[0]]
        if len(sub) < 2:
            continue
        tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
        m = tv.fit_transform(sub)
        sc = np.asarray(m.mean(axis=0)).flatten()
        names = tv.get_feature_names_out()
        top15 = [names[i] for i in np.argsort(-sc)[:15]]
        topic_rows.append({"method": method, "cluster": int(c), "n_docs": int(n),
                           "top15_tfidf": ", ".join(top15),
                           "topic_label": " & ".join(w.title() for w in top15[:2]),
                           "npmi": npmi(top15[:10])})
    scores = [r["npmi"] for r in topic_rows if r["method"] == method and r["npmi"] is not None]
    metric_rows.append({
        "representation": CFG["representation"], "method": method, "k_primary": K,
        "n_topics": int(len(sizes)), "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
        "noise_pct": round(100 * float((~mask).mean()), 2),
        "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
        "median_cluster_size": float(sizes.median()),
        "silhouette": round(float(silhouette_score(E[mask], lab[mask])), 4),
        "davies_bouldin": round(float(davies_bouldin_score(E[mask], lab[mask])), 4),
        "trustworthiness": round(T, 4),
        "mean_npmi": round(float(np.mean(scores)), 4) if scores else None,
        "median_npmi": round(float(np.median(scores)), 4) if scores else None,
    })

tag = CFG["name"]
np.save(ROOT / f"features_{tag}.npy", Xs)
pd.DataFrame(E, columns=["UMAP1", "UMAP2"]).to_csv(ROOT / f"umap_{tag}.csv", index=False)
pd.DataFrame({"PMID": pmids, "KMeans_Cluster": km, "HDBSCAN_Cluster": hdb,
              "Hierarchical_Cluster": ward}).to_csv(ROOT / f"assignments_{tag}.csv", index=False)
pd.DataFrame(metric_rows).to_csv(ROOT / f"metrics_{tag}.csv", index=False)
pd.DataFrame(topic_rows).to_csv(ROOT / f"topic_keywords_{tag}.csv", index=False)
pd.DataFrame(size_rows).to_csv(ROOT / f"cluster_sizes_{tag}.csv", index=False)
summary = {"config": CFG, "environment": env,
           "dataset": {"sha256": h, "rows": len(raw), "clean_docs": len(docs),
                       "first_pmid": int(raw.PMID.iloc[0]), "last_pmid": int(raw.PMID.iloc[-1])},
           "truncation": trunc, "k_primary": K, "metrics": metric_rows}
(ROOT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(json.dumps({"tag": tag, "n_topics": [r["n_topics"] for r in metric_rows],
                  "silhouette": [r["silhouette"] for r in metric_rows],
                  "mean_npmi": [r["mean_npmi"] for r in metric_rows]}, indent=2, default=str), flush=True)
print("PINNED_CORE_DONE", flush=True)
