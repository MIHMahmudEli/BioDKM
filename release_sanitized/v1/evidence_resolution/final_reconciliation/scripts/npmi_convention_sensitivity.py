"""Targeted NPMI convention-sensitivity check on genuine topic keywords.

Convention A (authoritative): pairs with zero document co-occurrence are
undefined and skipped. Convention B (historical): such pairs receive -1 and are
averaged. Both are computed from the same CountVectorizer basis and the same
saved top-10 keywords; no configuration is selected on performance.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
OUT.mkdir(parents=True, exist_ok=True)
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
docs = [d for d in (clean(t) for t in raw.Abstract) if d]
assert len(docs) == 14064
bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]

def topic_npmi(words, convention):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2:
        return None, 0, 0
    vals, nskip = [], 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pi, pj = wf[a] / ND, wf[b] / ND
            pij = float(B[:, a].multiply(B[:, b]).sum()) / ND
            if pij < 1e-12:
                nskip += 1
                if convention == "historical_penalty":
                    vals.append(-1.0)
                continue
            vals.append(float(np.clip(np.log(pij / (pi * pj + 1e-12)) /
                                      (-np.log(pij + 1e-12)), -1, 1)))
    return (float(np.mean(vals)) if vals else None), nskip, len(ids) * (len(ids) - 1) // 2

rows = []
for tag in ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]:
    K = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
    M = pd.read_csv(AV / tag / f"metrics_{tag}.csv")
    for method in ["KMeans", "HDBSCAN", "Hierarchical"]:
        sub = K[K.method == method]
        a, b, skipped, pairs = [], [], 0, 0
        for _, r in sub.iterrows():
            words = [w.strip() for w in str(r.top15_tfidf).split(",")][:10]
            va, sk, tot = topic_npmi(words, "authoritative_skip")
            vb, _, _ = topic_npmi(words, "historical_penalty")
            if va is not None: a.append(va)
            if vb is not None: b.append(vb)
            skipped += sk; pairs += tot
        rep = M[M.method == method].iloc[0]
        rows.append({"representation": tag, "method": method,
                     "n_topics": int(rep.n_topics),
                     "n_scored": len(a), "pair_count": pairs, "zero_cooc_pairs": skipped,
                     "zero_cooc_fraction": round(skipped / pairs, 4) if pairs else None,
                     "npmi_authoritative_skip": round(float(np.mean(a)), 4) if a else None,
                     "npmi_historical_penalty": round(float(np.mean(b)), 4) if b else None,
                     "npmi_stored_authoritative": rep.mean_npmi,
                     "reproduces_stored": bool(a and abs(np.mean(a) - rep.mean_npmi) < 0.0001)})
D = pd.DataFrame(rows)
D.to_csv(OUT / "npmi_convention_sensitivity.csv", index=False)
summary = {"definition_A": "undefined (zero co-occurrence) pairs skipped; mean over defined pairs",
           "definition_B": "undefined pairs assigned -1 and included in the mean",
           "basis": "CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words=english); 14,064 cleaned docs",
           "keywords": "verbatim top-10 of each cluster's saved top-15 mean-TF-IDF terms",
           "convention_selected": "A (authoritative) retained; B reported only as sensitivity, not selected",
           "rows": D.to_dict("records")}
(OUT / "npmi_convention_sensitivity.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(D.to_string(index=False))
print("SENSITIVITY_DONE")
