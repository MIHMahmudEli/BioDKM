"""Verify original artifacts are unchanged and hash all new rerun outputs."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "evidence_resolution"
RERUN = RES / "reruns"

old = json.loads((RES / "config/metadata.json").read_text(encoding="utf-8"))["source_hashes"]
checks = []
for rel, info in old.items():
    p = ROOT / rel
    now = hashlib.sha256(p.read_bytes()).hexdigest()
    checks.append({"artifact": rel, "expected_sha256": info["sha256"],
                   "current_sha256": now, "unchanged": now == info["sha256"]})
pd_checks = __import__("pandas").DataFrame(checks)
pd_checks.to_csv(RERUN / "config/original_artifact_integrity.csv", index=False)

rows = []
for p in sorted(RERUN.rglob("*")):
    if p.is_file() and p.name != "original_artifact_integrity.csv":
        rows.append({"file": p.relative_to(RERUN).as_posix(), "bytes": p.stat().st_size,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
__import__("pandas").DataFrame(rows).to_csv(RERUN / "config/output_manifest.csv", index=False)
print("original unchanged:", pd_checks.unchanged.all())
print("new files:", len(rows))
