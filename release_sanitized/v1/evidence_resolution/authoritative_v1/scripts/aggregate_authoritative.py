"""Combine authoritative core-kernel metrics and environment metadata into one table."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1"
OUT = AV / "kaggle_outputs"
MET = AV / "metrics"
TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm", "biobert_delete"]

metric_rows, env_rows, trunc_rows = [], [], []
for tag in TAGS:
    d = OUT / tag
    mp = d / f"metrics_{tag}.csv"
    jp = d / f"summary_{tag}.json"
    if not mp.exists() or not jp.exists():
        print(f"MISSING {tag}"); continue
    M = pd.read_csv(mp); j = json.loads(jp.read_text(encoding="utf-8"))
    M["tag"] = tag
    M["model_id"] = j["config"].get("model_id", "TF-IDF")
    M["model_revision"] = j["config"].get("model_revision", "n/a")
    M["preprocessing"] = j["config"].get("preprocessing")
    metric_rows.append(M)
    e = j["environment"]
    env_rows.append({"tag": tag, "python": e.get("python"), "torch": e.get("torch"),
                     "transformers": e.get("transformers"), "sklearn": e.get("sklearn"),
                     "umap": e.get("umap"), "hdbscan": e.get("hdbscan"),
                     "gpu_name": e.get("gpu_name"), "feature_shape": str(e.get("feature_shape")),
                     "embedding_seconds": e.get("embedding_seconds"),
                     "trustworthiness_subsample": e.get("trustworthiness_subsample"),
                     "dataset_sha256": j["dataset"]["sha256"], "dataset_rows": j["dataset"]["rows"],
                     "clean_docs": j["dataset"]["clean_docs"]})
    t = j["truncation"]
    if t.get("window") is not None:
        trunc_rows.append({"tag": tag, "window": t["window"], "mean_tokens": t["mean_tokens"],
                           "median_tokens": t["median_tokens"], "max_tokens": t["max_tokens"],
                           "pct_exceeding": t["pct_exceeding"]})

if metric_rows:
    allm = pd.concat(metric_rows, ignore_index=True)
    allm.to_csv(MET / "authoritative_core_metrics.csv", index=False)
    pd.DataFrame(env_rows).to_csv(MET / "authoritative_environment.csv", index=False)
    pd.DataFrame(trunc_rows).to_csv(MET / "authoritative_tokenizer_truncation.csv", index=False)
    cols = ["tag", "method", "n_topics", "core_docs", "noise_docs", "noise_pct",
            "silhouette", "davies_bouldin", "trustworthiness", "mean_npmi"]
    print(allm[[c for c in cols if c in allm.columns]].to_string(index=False))
    print("\nEnvironments:", len(env_rows), " Truncation rows:", len(trunc_rows))
else:
    print("NO_AUTHORITATIVE_OUTPUTS_YET")
