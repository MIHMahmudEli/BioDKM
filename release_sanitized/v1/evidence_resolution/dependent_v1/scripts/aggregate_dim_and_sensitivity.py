"""Aggregate dimensionality ablation and hyperparameter sensitivity evidence."""
from pathlib import Path
import pandas as pd
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
D = ROOT / "evidence_resolution/dependent_v1"
MET = D / "metrics"
rows = []
# Authoritative 2-D reference
b = pd.read_csv(ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs/biobert/metrics_biobert.csv")
r = b.query("method=='HDBSCAN'").iloc[0]
rows.append({"configuration": "authoritative_dim2", "source": "authoritative_v1/biobert", "status": "complete",
             "n_topics": int(r.n_topics), "core_docs": int(r.core_docs), "noise_pct": r.noise_pct,
             "silhouette": r.silhouette, "davies_bouldin": r.davies_bouldin,
             "trustworthiness": r.trustworthiness, "mean_npmi": r.mean_npmi})
# Repaired GPU dimensionality runs
for dim in [5, 10, 20, 50]:
    p = D / f"kaggle_outputs/dim{dim}/result.csv"
    x = pd.read_csv(p).iloc[0]
    rows.append({"configuration": f"dim{dim}_repaired", "source": f"dependent_v1/kaggle_outputs/dim{dim}",
                 "status": "complete (PMID-keyed projection+assignments)", "n_topics": int(x.n_topics),
                 "core_docs": int(x.core_docs), "noise_pct": x.noise_pct, "silhouette": x.silhouette,
                 "davies_bouldin": x.davies_bouldin, "trustworthiness": x.trustworthiness, "mean_npmi": x.mean_npmi})
pd.DataFrame(rows).to_csv(MET / "dimensionality_ablation_authoritative.csv", index=False)

# Hyperparameter sensitivity: archived genuine GPU grid + repaired + ablation configurations
g = pd.read_csv(ROOT / "evidence_resolution/reruns/biobert_diagnostics/metrics/kaggle_gpu_diagnostics_combined.csv")
g = g[g["status"] == "OK"]
sens = []
for _, x in g.iterrows():
    sens.append({"configuration": x["worker"], "family": "v2 GPU grid", "n_topics": int(x.n_topics),
                 "noise_pct": x.noise_pct, "silhouette": x.silhouette,
                 "davies_bouldin": x.davies_bouldin, "mean_npmi": x.mean_npmi,
                 "trustworthiness": x.trustworthiness, "status": "completed; kernel ERROR at final print only"})
for x in rows:
    sens.append({"configuration": x["configuration"], "family": "authoritative/repaired",
                 "n_topics": x["n_topics"], "noise_pct": x["noise_pct"], "silhouette": x["silhouette"],
                 "davies_bouldin": x["davies_bouldin"], "mean_npmi": x["mean_npmi"],
                 "trustworthiness": x["trustworthiness"], "status": x["status"]})
ab = pd.read_csv(MET / "noise_ablation_authoritative.csv")
for _, x in ab.query("scope=='matched_core'").iterrows():
    sens.append({"configuration": "matched_core_" + x["config"], "family": "matched-core ablation",
                 "n_topics": x["n_clusters"], "noise_pct": 0, "silhouette": x["silhouette"],
                 "davies_bouldin": x["davies_bouldin"], "mean_npmi": x["mean_npmi"],
                 "trustworthiness": None, "status": "local recomputation from authoritative TF-IDF"})
pd.DataFrame(sens).to_csv(MET / "hyperparameter_sensitivity_dependent.csv", index=False)
print("DIM_SENSITIVITY_DONE", len(rows), len(sens))
print(pd.DataFrame(rows).to_string(index=False))
