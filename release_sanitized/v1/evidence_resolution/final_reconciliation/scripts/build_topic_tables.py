"""Derive Section 4.2 macro/micro topic rows from authoritative artifacts."""
from pathlib import Path
import pandas as pd
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
DM = ROOT / "evidence_resolution/dependent_v1/metrics"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
TAGS = [("tfidf", "TF-IDF"), ("biobert", "BioBERT"), ("pubmedbert", "PubMedBERT"),
        ("scibert", "SciBERT"), ("minilm", "Sentence-MiniLM")]

macro, micro = [], []
for tag, rep in TAGS:
    K = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
    A = pd.read_csv(AV / tag / f"assignments_{tag}.csv")
    for _, r in K[K.method == "KMeans"].sort_values("cluster").iterrows():
        words = [w.strip() for w in str(r.top15_tfidf).split(",")]
        macro.append({"representation": rep, "cluster": int(r.cluster), "n_docs": int(r.n_docs),
                      "auto_label": r.topic_label, "top5_exact": ", ".join(words[:5]),
                      "npmi": round(float(r.npmi), 4)})
    sub = K[K.method == "HDBSCAN"].sort_values("npmi", ascending=False)
    assert int((A.HDBSCAN_Cluster != -1).sum()) == int(sub.n_docs.sum())
    chosen = []
    for rank, (_, r) in enumerate(sub.head(3).iterrows(), 1):
        chosen.append((f"top-{rank}", r))
    largest = sub.sort_values("n_docs", ascending=False).iloc[0]
    if int(largest.cluster) not in [int(r.cluster) for _, r in chosen]:
        chosen.append(("largest", largest))
    for kind, r in chosen:
        words = [w.strip() for w in str(r.top15_tfidf).split(",")]
        micro.append({"representation": rep, "selection": kind, "cluster": int(r.cluster),
                      "n_docs": int(r.n_docs), "share_of_core_pct": round(100 * int(r.n_docs) / int(sub.n_docs.sum()), 2),
                      "auto_label": r.topic_label, "top8_exact": ", ".join(words[:8]),
                      "npmi": round(float(r.npmi), 4)})
pd.DataFrame(macro).to_csv(OUT / "section42_macro_rows.csv", index=False)
pd.DataFrame(micro).to_csv(OUT / "section42_micro_rows.csv", index=False)
print("MACRO", len(macro), "MICRO", len(micro))
print(pd.DataFrame(micro).to_string(index=False))
