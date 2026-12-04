"""Targeted projection-refit stability experiment.

Uses verified authoritative normalized features (no transformer inference).
Ten predefined 80% document subsamples; UMAP independently refitted for every
subsample; clustering re-fit under the frozen protocol. Compares partitions on
common PMIDs. All runs, including degenerate ones, are preserved.
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import umap, hdbscan
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
OUT = ROOT / "evidence_resolution/final_reconciliation/projection_refit"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
FOLDS = 10
SEED = 42

def clustering(E):
    return {"KMeans": KMeans(n_clusters=5, random_state=SEED, n_init=10).fit_predict(E),
            "HDBSCAN": hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean").fit_predict(E),
            "Hierarchical": AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(E)}

all_rows, all_assign = [], []
for tag in TAGS:
    X = np.load(AV / tag / f"features_{tag}.npy")
    A = pd.read_csv(AV / tag / f"assignments_{tag}.csv")
    Efull = pd.read_csv(AV / tag / f"umap_{tag}.csv")[["UMAP1", "UMAP2"]].values
    pmids = A.PMID.values
    assert X.shape[0] == len(A) == 14064
    t0 = time.time()
    for fold in range(FOLDS):
        rng = np.random.RandomState(SEED + fold)
        idx = np.sort(rng.choice(len(A), size=int(0.8 * len(A)), replace=False))
        Xs = X[idx]
        Eref = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                         metric="cosine", random_state=SEED).fit_transform(Xs)
        Efix = Efull[idx]
        ref = clustering(Eref)
        fix = clustering(Efix)
        full = {c: A[c].values[idx] for c in ["KMeans_Cluster", "HDBSCAN_Cluster", "Hierarchical_Cluster"]}
        for method, key in [("KMeans", "KMeans_Cluster"), ("HDBSCAN", "HDBSCAN_Cluster"),
                            ("Hierarchical", "Hierarchical_Cluster")]:
            r, f, fu = ref[method], fix[method], full[key]
            mask = r != -1
            sizes = pd.Series(r[mask]).value_counts() if mask.sum() else pd.Series(dtype=int)
            sil = round(float(silhouette_score(Eref[mask], r[mask])), 4) if len(sizes) > 1 else None
            db = round(float(davies_bouldin_score(Eref[mask], r[mask])), 4) if len(sizes) > 1 else None
            T = float(trustworthiness(Xs[::4], Eref[::4], n_neighbors=15, metric="cosine"))
            all_rows.append({"representation": tag, "fold": fold, "method": method,
                             "n_common_docs": len(idx), "topics_refit": int(len(sizes)),
                             "core_refit": int(mask.sum()), "noise_refit": int((~mask).sum()),
                             "coverage_pct": round(100 * mask.mean(), 2),
                             "silhouette_refit": sil, "db_refit": db, "trust_refit": round(T, 4),
                             "ARI_vs_full": round(float(adjusted_rand_score(fu, r)), 4),
                             "AMI_vs_full": round(float(adjusted_mutual_info_score(fu, r)), 4),
                             "ARI_vs_fixed_projection": round(float(adjusted_rand_score(f, r)), 4),
                             "AMI_vs_fixed_projection": round(float(adjusted_mutual_info_score(f, r)), 4),
                             "noise_agreement_vs_full": round(float(np.mean((fu == -1) == (r == -1))), 4)})
            for name, lab in [("refit", r), ("fixed_projection_refit", f)]:
                all_assign.append(pd.DataFrame({"representation": tag, "fold": fold, "method": method,
                                                "variant": name, "PMID": pmids[idx], "Cluster": lab}))
    print(tag, "done", round(time.time() - t0, 1), "s", flush=True)

R = pd.DataFrame(all_rows)
R.to_csv(ROOT / "evidence_resolution/final_reconciliation/metrics/projection_refit_stability.csv", index=False)
pd.concat(all_assign, ignore_index=True).to_csv(OUT / "refit_assignments.csv", index=False)
print("PROJECTION_REFIT_DONE", len(R), flush=True)
