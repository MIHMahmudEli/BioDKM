"""Repeated subsampling stability, full-partition ARI/AMI and sentinel replication.

All partitions come from authoritative_v1 only. Subsampling holds the documented
projection fixed and resamples documents; this tests clustering-stage stability,
not projection re-fit stability (explicitly noted as a limitation).
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
import hdbscan
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
MET = ROOT / "evidence_resolution/dependent_v1/metrics"
TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
N_FOLDS = 10
FRAC = 0.8
COL = {"KMeans": "KMeans_Cluster", "HDBSCAN": "HDBSCAN_Cluster", "Hierarchical": "Hierarchical_Cluster"}

stab, pair, sentinel = [], [], []
store = {}
for tag in TAGS:
    d = AV / tag
    A = pd.read_csv(d / f"assignments_{tag}.csv")
    E = pd.read_csv(d / f"umap_{tag}.csv")[["UMAP1", "UMAP2"]].values
    K = pd.read_csv(d / f"topic_keywords_{tag}.csv")
    store[tag] = (A, E, K)
    for f in range(N_FOLDS):
        rng = np.random.RandomState(42 + f)
        idx = np.sort(rng.choice(len(A), size=int(FRAC * len(A)), replace=False))
        for method, col in COL.items():
            full = A[col].values[idx]
            if method == "KMeans":
                new = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(E[idx])
            elif method == "Hierarchical":
                new = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(E[idx])
            else:
                new = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E[idx])
            stab.append({"representation": tag, "method": method, "fold": f,
                         "n_docs": len(idx),
                         "ARI": round(float(adjusted_rand_score(full, new)), 4),
                         "AMI": round(float(adjusted_mutual_info_score(full, new)), 4),
                         "noise_agreement": round(float(np.mean((full == -1) == (new == -1))), 4),
                         "protocol": "fixed authoritative UMAP; 80% document resample; clustering re-fit"})

# Full-partition agreement between representations on shared PMIDs (no lineage mixing)
for i, t1 in enumerate(TAGS):
    for t2 in TAGS[i+1:]:
        A1, _, _ = store[t1]; A2, _, _ = store[t2]
        assert np.array_equal(A1.PMID.values, A2.PMID.values)
        for method, col in COL.items():
            pair.append({"rep_a": t1, "rep_b": t2, "method": method,
                         "ARI": round(float(adjusted_rand_score(A1[col].values, A2[col].values)), 4),
                         "AMI": round(float(adjusted_mutual_info_score(A1[col].values, A2[col].values)), 4),
                         "scope": "full 14,064 documents; authoritative representations only"})

# Sentinel topics: top-NPMI HDBSCAN topics replicated by keyword overlap
sets = {}
for tag in TAGS:
    K = store[tag][2]
    sub = K[K.method == "HDBSCAN"].sort_values("npmi", ascending=False).head(10)
    sets[tag] = [set(w.strip() for w in str(r.top15_tfidf).split(",")) for _, r in sub.iterrows()]
for tag in TAGS:
    for j, ws in enumerate(sets[tag]):
        hits = {o: max((len(ws & ow) / len(ws | ow) for ow in sets[o]), default=0.0)
                for o in TAGS if o != tag}
        best = max(hits, key=hits.get)
        sentinel.append({"representation": tag, "sentinel_rank": j + 1,
                         "max_keyword_jaccard": round(hits[best], 4), "best_match_representation": best,
                         "replicated_jaccard_ge_0.3": bool(hits[best] >= 0.3),
                         "status": "exploratory topic-level inference (not independent replication)"})

pd.DataFrame(stab).to_csv(MET / "subsampling_stability_authoritative.csv", index=False)
pd.DataFrame(pair).to_csv(MET / "cross_representation_ari_ami.csv", index=False)
pd.DataFrame(sentinel).to_csv(MET / "sentinel_topic_replication.csv", index=False)
print("STABILITY_DONE", len(stab), len(pair), len(sentinel))
print(pd.DataFrame(stab).groupby(["representation", "method"])[["ARI", "AMI"]].mean().round(4).to_string())
print("\nCross-representation HDBSCAN ARI:")
print(pd.DataFrame(pair).query("method=='HDBSCAN'").to_string(index=False))
