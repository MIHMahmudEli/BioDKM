"""Controlled text-source / input-window diagnostic (one factor at a time).

Usage: python diagnose_text_window.py <cleaned|raw> <128|256|512>
"""
import sys, re, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch, nltk
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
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
MODE, WINDOW = sys.argv[1], int(sys.argv[2])
MODEL_ID, SEED = "dmis-lab/biobert-v1.1", 42

raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
if MODE == "raw":
    docs = raw.Abstract.astype(str).tolist()
else:
    def clean(t):
        t = str(t).lower(); t = re.sub(r"[^a-zA-Z\s]", " ", t)
        return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
    docs = [clean(t) for t in raw.Abstract]
    docs = [d for d in docs if len(d) > 0]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
lens = []
for i in range(0, len(docs), 500):
    enc = tok(docs[i:i+500], padding=False, truncation=False, add_special_tokens=True)
    lens.extend([len(x) for x in enc["input_ids"]])
lens = np.array(lens)
trunc = {
    "mode": MODE, "window": WINDOW, "n_docs": len(lens),
    "token_len_mean": round(float(lens.mean()), 2), "token_len_median": int(np.median(lens)),
    "token_len_p95": int(np.percentile(lens, 95)), "token_len_max": int(lens.max()),
    "n_exceeding_window": int((lens > WINDOW).sum()),
    "pct_exceeding_window": round(100 * (lens > WINDOW).mean(), 2),
}
(D / "metrics").mkdir(parents=True, exist_ok=True)
pd.DataFrame([trunc]).to_csv(D / f"metrics/truncation_{MODE}_{WINDOW}.csv", index=False)
print(json.dumps(trunc, indent=2), flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMB_FILE = D / f"embeddings/embeddings_{MODE}_{WINDOW}.npy"
t0 = 0.0
if EMB_FILE.exists():
    X = np.load(EMB_FILE)
    t0 = time.time()
    print(f"embeddings resumed: {X.shape}", flush=True)
else:
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    torch.manual_seed(SEED)
    emb = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(docs), 32):
            enc = tok(docs[i:i+32], padding=True, truncation=True, max_length=WINDOW, return_tensors="pt").to(device)
            out = model(**enc)
            m = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
            emb.append(pooled.cpu().numpy())
    X = normalize(np.vstack(emb), norm="l2")
    np.save(EMB_FILE, X)
    print(f"embedding {X.shape} in {time.time()-t0:.1f}s", flush=True)

E = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED).fit_transform(X)
lab = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
mask = lab != -1
sizes = pd.Series(lab[mask]).value_counts()

# NPMI from cleaned corpus vocabulary (common basis for comparability)
def clean_text(t):
    t = str(t).lower(); t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
clean_by_row = [clean_text(t) for t in raw.Abstract]
clean_docs = [d for d in clean_by_row if len(d) > 0]
vec = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = vec.fit_transform(clean_docs)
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

scores = []
for c in sorted(set(lab[mask])):
    sub_docs = [clean_by_row[i] for i in np.where(mask & (lab == c))[0] if clean_by_row[i]]
    if len(sub_docs) < 2:
        continue
    tv = TfidfVectorizer(max_features=200, min_df=1, stop_words="english")
    m = tv.fit_transform(sub_docs)
    sc = np.asarray(m.mean(axis=0)).flatten()
    words = [tv.get_feature_names_out()[i] for i in np.argsort(-sc)[:10]]
    scores.append(topic_npmi(words))
res = pd.DataFrame([{
    "config": f"{MODE}_{WINDOW}", "n_topics": int(len(set(lab[mask]))),
    "core_docs": int(mask.sum()), "noise_pct": round(100 * (~mask).mean(), 2),
    "min_cluster_size": int(sizes.min()) if len(sizes) else None,
    "max_cluster_size": int(sizes.max()) if len(sizes) else None,
    "median_cluster_size": float(sizes.median()) if len(sizes) else None,
    "silhouette": round(silhouette_score(E[mask], lab[mask]), 4) if len(set(lab[mask])) > 1 else None,
    "davies_bouldin": round(davies_bouldin_score(E[mask], lab[mask]), 4) if len(set(lab[mask])) > 1 else None,
    "mean_npmi": round(float(np.mean(scores)), 4) if scores else None,
    "pct_truncated": trunc["pct_exceeding_window"],
    "embedding_seconds": round(time.time()-t0, 1),
}])
res.to_csv(D / f"metrics/text_window_{MODE}_{WINDOW}.csv", index=False)
print(res.to_string(index=False), flush=True)
print("WINDOW_DIAGNOSTIC_DONE", flush=True)
