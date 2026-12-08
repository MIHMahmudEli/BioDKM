"""Bootstrap intervals, effect sizes and multiplicity-adjusted comparisons.

Topic-level inference uses per-topic NPMI from authoritative artifacts and is
explicitly EXPLORATORY. Document-level silhouette bootstrap resamples documents
from the authoritative core subset. No synthetic scores are used.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import silhouette_score
from itertools import combinations

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
MET = ROOT / "evidence_resolution/dependent_v1/metrics"
TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
rng = np.random.default_rng(42)

topic_scores, boot_rows, sil_rows = {}, [], []
for tag in TAGS:
    d = AV / tag
    K = pd.read_csv(d / f"topic_keywords_{tag}.csv")
    A = pd.read_csv(d / f"assignments_{tag}.csv")
    E = pd.read_csv(d / f"umap_{tag}.csv")[["UMAP1", "UMAP2"]].values
    sub = K[K.method == "HDBSCAN"]
    scores = sub.npmi.dropna().values.astype(float)
    topic_scores[tag] = scores
    # Topic-level bootstrap of mean NPMI (resample topics with replacement)
    draws = np.array([rng.choice(scores, size=len(scores), replace=True).mean() for _ in range(1000)])
    boot_rows.append({"representation": tag, "metric": "mean_topic_npmi", "level": "topic",
                      "n_obs": len(scores), "n_boot": 1000,
                      "estimate": round(float(scores.mean()), 4),
                      "ci_low": round(float(np.percentile(draws, 2.5)), 4),
                      "ci_high": round(float(np.percentile(draws, 97.5)), 4),
                      "seed": 42, "status": "exploratory topic-level inference"})
    # Document-level bootstrap of silhouette (HDBSCAN core, 2,000 docs per draw)
    lab = A.HDBSCAN_Cluster.values
    mask = lab != -1
    idx = np.where(mask)[0]
    est = float(silhouette_score(E[idx], lab[idx]))
    draws2 = []
    for _ in range(100):
        s = rng.choice(idx, size=min(2000, len(idx)), replace=False)
        if len(set(lab[s])) > 1:
            draws2.append(silhouette_score(E[s], lab[s]))
    boot_rows.append({"representation": tag, "metric": "silhouette_hdbscan_core", "level": "document",
                      "n_obs": len(idx), "n_boot": len(draws2), "estimate": round(est, 4),
                      "ci_low": round(float(np.percentile(draws2, 2.5)), 4),
                      "ci_high": round(float(np.percentile(draws2, 97.5)), 4),
                      "seed": 42, "status": "document-level; 2,000-document subsamples"})
    sil_rows.append({"representation": tag, "silhouette": est})

# Pairwise comparisons on per-topic NPMI
pairs = []
for a, b in combinations(TAGS, 2):
    x, y = topic_scores[a], topic_scores[b]
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    pooled = np.sqrt(((len(x)-1)*x.var(ddof=1) + (len(y)-1)*y.var(ddof=1)) / (len(x)+len(y)-2))
    d = (x.mean() - y.mean()) / pooled if pooled > 0 else None
    pairs.append({"rep_a": a, "rep_b": b, "n_a": len(x), "n_b": len(y),
                  "mean_a": round(float(x.mean()), 4), "mean_b": round(float(y.mean()), 4),
                  "cohens_d": round(float(d), 4) if d is not None else None,
                  "U": float(u), "p_raw": float(p),
                  "level": "topic", "status": "exploratory topic-level inference; topics are not independent replicates"})
# Holm adjustment across the 10 raw p-values
order = np.argsort([r["p_raw"] for r in pairs])
m = len(pairs)
prev = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m - rank) * pairs[i]["p_raw"])
    prev = max(prev, adj)
    pairs[i]["p_holm"] = float(prev)
    pairs[i]["significant_holm_0.05"] = bool(prev < 0.05)

pd.DataFrame(boot_rows).to_csv(MET / "bootstrap_intervals_dependent.csv", index=False)
pd.DataFrame(pairs).to_csv(MET / "effect_sizes_multiplicity_adjusted.csv", index=False)
print("STATISTICS_DONE", len(boot_rows), len(pairs))
print(pd.DataFrame(boot_rows).to_string(index=False))
print("\n", pd.DataFrame(pairs)[["rep_a", "rep_b", "cohens_d", "p_raw", "p_holm", "significant_holm_0.05"]].to_string(index=False))
