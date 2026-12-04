"""Repair incomplete dim5/10/20/20/50 GPU diagnostics locally.

Reuses the verified BioBERT embeddings downloaded from the v2 kernels and
recomputes the missing projection.csv / assignments.csv and metrics on CPU.
No GPU recomputation is performed. Results are cross-checked against the
original v2 result.csv so a mismatch is surfaced, not silently overwritten.
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import nltk
import umap, hdbscan
from sklearn.metrics import silhouette_score, davies_bouldin_score

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1"
V2 = ROOT / "evidence_resolution/reruns/kaggle_outputs_v2"
OUT = AV / "diagnostics/dim_repairs"
OUT.mkdir(parents=True, exist_ok=True)

try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

def clean(t):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
KEEP = [i for i, t in enumerate(raw.Abstract) if clean(t)]
PMIDS = raw.PMID.values[KEEP]

rows = []
for dim in [5, 10, 20, 50]:
    tag = f"dim{dim}"
    src = V2 / tag
    emb = np.load(src / "embeddings.npy")
    assert emb.shape == (14064, 768), (tag, emb.shape)
    red = umap.UMAP(n_components=dim, n_neighbors=15, min_dist=0.1,
                    metric="cosine", random_state=42)
    E = red.fit_transform(emb)
    lab = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E)
    mask = lab != -1
    sizes = pd.Series(lab[mask]).value_counts().sort_index()
    if mask.sum() > 1 and lab[mask].min() != lab[mask].max():
        s = round(float(silhouette_score(E[mask], lab[mask])), 4)
        db = round(float(davies_bouldin_score(E[mask], lab[mask])), 4)
    else:
        s, db = None, None
    pd.DataFrame(E, columns=[f"D{i+1}" for i in range(dim)]).to_csv(OUT / f"projection_{tag}.csv", index=False)
    pd.DataFrame({"PMID": PMIDS, "Cluster": lab}).to_csv(OUT / f"assignments_{tag}.csv", index=False)

    orig = pd.read_csv(src / "result.csv").iloc[0]
    r = {"tag": tag, "dim": dim, "source": "v2 verified embeddings (CPU recompute)",
         "embedding_sha256": __import__("hashlib").sha256((src / "embeddings.npy").read_bytes()).hexdigest(),
         "n_topics": int(len(sizes)), "core_docs": int(mask.sum()), "noise_docs": int((~mask).sum()),
         "silhouette": s, "davies_bouldin": db,
         "orig_n_topics": int(orig.get("n_topics", -1)), "orig_silhouette": orig.get("silhouette"),
         "orig_davies_bouldin": orig.get("davies_bouldin")}
    r["topics_match"] = r["n_topics"] == r["orig_n_topics"]
    r["sil_match"] = (abs(s - float(r["orig_silhouette"])) < 0.02) if s is not None and r["orig_silhouette"] is not None else None
    rows.append(r)
    print(tag, r, flush=True)

pd.DataFrame(rows).to_csv(AV / "metrics/dim_repairs_validation.csv", index=False)
(OUT / "README.md").write_text(
    "# dim diagnostics repair\n"
    "Recomputed projection/assignments locally from the byte-verified v2 embeddings "
    "(no GPU). Original v2 metrics are retained; matches are cross-checked in "
    "`metrics/dim_repairs_validation.csv`. Both original and repaired artifacts are preserved.\n",
    encoding="utf-8")
print("DIM_REPAIR_DONE", flush=True)
