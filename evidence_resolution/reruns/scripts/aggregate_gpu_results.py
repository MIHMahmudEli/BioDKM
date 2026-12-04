"""Aggregate pulled Kaggle GPU diagnostic outputs into one verified table."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "evidence_resolution/reruns/kaggle_outputs_v2"
MET = ROOT / "evidence_resolution/reruns/biobert_diagnostics/metrics"
MET.mkdir(parents=True, exist_ok=True)
rows = []
for d in sorted(OUT.iterdir()):
    if not d.is_dir():
        continue
    f = d / "result.csv"
    jf = d / "result.json"
    if f.exists():
        r = pd.read_csv(f).iloc[0].to_dict()
    elif jf.exists():
        r = json.loads(jf.read_text(encoding="utf-8"))
    else:
        rows.append({"tag": d.name, "status": "NO_OUTPUT"})
        continue
    r["tag"] = d.name
    r["status"] = "OK"
    rows.append(r)
combined = pd.DataFrame(rows)
combined.to_csv(MET / "kaggle_gpu_diagnostics_combined.csv", index=False)
cols = [c for c in ["tag", "status", "gpu_name", "transformers", "torch", "n_topics", "noise_pct",
                    "silhouette", "davies_bouldin", "mean_npmi", "trustworthiness",
                    "pct_truncated" if "pct_truncated" in combined.columns else "truncation"] if c in combined.columns]
print(combined[cols].to_string(index=False))
