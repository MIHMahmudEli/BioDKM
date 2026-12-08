"""Derive and verify every Table 4 cell from authoritative source artifacts."""
from pathlib import Path
import pandas as pd
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
rows = []
for tag, rep in [("tfidf", "TF-IDF"), ("biobert", "BioBERT"), ("pubmedbert", "PubMedBERT"),
                 ("scibert", "SciBERT"), ("minilm", "Sentence-MiniLM")]:
    M = pd.read_csv(AV / tag / f"metrics_{tag}.csv")
    A = pd.read_csv(AV / tag / f"assignments_{tag}.csv")
    assert len(A) == 14064 and A.PMID.nunique() == 14064
    for _, r in M.iterrows():
        method = r["method"]
        lab = A[{"KMeans": "KMeans_Cluster", "HDBSCAN": "HDBSCAN_Cluster",
                 "Hierarchical": "Hierarchical_Cluster"}[method]].values
        mask = lab != -1
        assert int(mask.sum()) == int(r.core_docs)
        sizes = pd.Series(lab[mask]).value_counts()
        assert int(len(sizes)) == int(r.n_topics)
        assert int(sizes.max()) == int(r.max_cluster_size)
        assert float(sizes.median()) == float(r.median_cluster_size)
        rows.append({"representation": rep, "algorithm": method, "topics": int(r.n_topics),
                     "core_docs": int(r.core_docs), "coverage_pct": round(100 * int(r.core_docs) / 14064, 2),
                     "noise_docs": int(r.noise_docs),
                     "silhouette": float(r.silhouette), "davies_bouldin": float(r.davies_bouldin),
                     "npmi": float(r.mean_npmi), "median_npmi": float(r.median_npmi),
                     "median_cluster_size": float(sizes.median()), "max_cluster_size": int(sizes.max()),
                     "largest_cluster_pct": round(100 * int(sizes.max()) / int(r.core_docs), 2)})
D = pd.DataFrame(rows)
D.to_csv(OUT / "table4_verified_cells.csv", index=False)
print(D.to_string(index=False))
print("TABLE4_CELLS_VERIFIED", len(D))
