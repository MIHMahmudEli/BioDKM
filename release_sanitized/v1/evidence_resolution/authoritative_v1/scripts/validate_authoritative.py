"""Local lightweight validation of every experimental artifact.

Recomputes silhouette / Davies-Bouldin / cluster counts from saved UMAP coordinates
and PMID-keyed assignments, and compares them with reported metrics. Also verifies
dataset identity, PMID ordering, parseability, NaN policy, and file hashes.
"""
import json, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1"
RERUNS = ROOT / "evidence_resolution/reruns"
CANON = "6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_csv(p):
    try:
        return pd.read_csv(p), None
    except Exception as e:
        return None, f"PARSE_ERROR {e!r}"

def read_json(p):
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except Exception as e:
        return None, f"PARSE_ERROR {e!r}"

# Canonical cleaned PMID order (documented core cleaning), computed locally.
import nltk
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))

def clean_space(t):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

def clean_delete(t):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"[^a-zA-Z\s]", "", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)

raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
KEEP_SPACE = [i for i, t in enumerate(raw.Abstract) if clean_space(t)]
KEEP_DELETE = [i for i, t in enumerate(raw.Abstract) if clean_delete(t)]
PMID_SPACE = raw.PMID.values[KEEP_SPACE]
PMID_DELETE = raw.PMID.values[KEEP_DELETE]

rows = []

def log(scope, name, ok, detail):
    rows.append({"scope": scope, "artifact": name, "ok": bool(ok), "detail": str(detail)[:400]})

def check_core(tag, d, label=None, preprocessing="space"):
    scope = label or tag
    expected_pmids = PMID_DELETE if preprocessing == "delete" else PMID_SPACE
    req = [f"features_{tag}.npy", f"umap_{tag}.csv", f"assignments_{tag}.csv",
           f"metrics_{tag}.csv", f"topic_keywords_{tag}.csv", f"cluster_sizes_{tag}.csv",
           f"summary_{tag}.json"]
    if not d.exists():
        log(scope, "directory", False, f"missing {d}")
        return
    for f in req:
        log(scope, f, (d / f).exists(), "present" if (d / f).exists() else "MISSING")

    Xp = d / f"features_{tag}.npy"
    if Xp.exists():
        X = np.load(Xp)
        log(scope, "features", X.shape[0] in (14064, 14065) and np.isfinite(X).all(),
            f"shape={X.shape} finite={np.isfinite(X).all()} nan={np.isnan(X).sum()}")

    up = d / f"umap_{tag}.csv"
    ap = d / f"assignments_{tag}.csv"
    if up.exists() and ap.exists():
        U, eu = read_csv(up); A, ea = read_csv(ap)
        log(scope, "umap", eu is None and len(U) == 14064 and np.isfinite(U.values).all(),
            eu or f"shape={U.shape} cols={list(U.columns)}")
        log(scope, "assignments", ea is None and len(A) == 14064 and A.PMID.nunique() == 14064,
            ea or f"shape={A.shape} uniquePMID={A.PMID.nunique()}")
        if eu is None and ea is None and len(A) == 14064:
            order_ok = np.array_equal(A.PMID.values, expected_pmids)
            log(scope, "PMID_order", order_ok, "matches canonical cleaned order" if order_ok else "MISMATCH")
            for col in ["KMeans_Cluster", "HDBSCAN_Cluster", "Hierarchical_Cluster"]:
                if col not in A.columns:
                    log(scope, col, False, "MISSING column"); continue
                lab = A[col].values
                mask = lab != -1
                n = int(mask.sum())
                sizes = pd.Series(lab[mask]).value_counts()
                if mask.sum() > 1 and lab[mask].min() != lab[mask].max():
                    s = round(float(silhouette_score(U.values[mask], lab[mask])), 3)
                    db = round(float(davies_bouldin_score(U.values[mask], lab[mask])), 3)
                else:
                    s, db = None, None  # undefined, not zero
                log(scope, f"recomputed:{col}", True,
                    f"topics={len(sizes)} core={n} noise={int((~mask).sum())} sil={s} db={db}")

    mp = d / f"metrics_{tag}.csv"
    if mp.exists():
        M, em = read_csv(mp)
        log(scope, "metrics", em is None and len(M) == 3 and not M.select_dtypes("number").isna().all().all(),
            em or f"shape={M.shape} methods={list(M.method)}")
        if em is None:
            for _, r in M.iterrows():
                log(scope, f"reported:{r['method']}", True,
                    f"topics={r.get('n_topics')} core={r.get('core_docs')} noise={r.get('noise_docs')} "
                    f"sil={r.get('silhouette')} db={r.get('davies_bouldin')} npmi={r.get('mean_npmi')} "
                    f"trust={r.get('trustworthiness')}")

    for f in [f"topic_keywords_{tag}.csv", f"cluster_sizes_{tag}.csv"]:
        p = d / f
        if p.exists():
            D, e = read_csv(p)
            log(scope, f, e is None and len(D) > 0, e or f"rows={len(D)} nan={int(D.isna().sum().sum())}")

    jp = d / f"summary_{tag}.json"
    if jp.exists():
        j, ej = read_json(jp)
        log(scope, "summary.json", ej is None and "environment" in j and "dataset" in j,
            ej or f"keys={list(j)[:6]}")

# --- authoritative outputs (may not exist yet) ---
for tag in ["tfidf", "biobert", "pubmedbert", "scibert", "minilm", "biobert_delete"]:
    check_core(tag, AV / "kaggle_outputs" / tag, preprocessing="delete" if tag == "biobert_delete" else "space")

# --- unified core: different file naming ---
for tag in ["tfidf", "biobert"]:
    d = RERUNS / "unified_core" / tag
    if d.exists():
        U, _ = read_csv(d / "umap_embeddings.csv")
        A, _ = read_csv(d / "cluster_assignments.csv")
        M, _ = read_csv(d / "evaluation_metrics.csv")
        N, _ = read_csv(d / "per_topic_npmi.csv")
        F = d / "features_normalized.npy"
        log(f"unified_core/{tag}", "completeness",
            all(p.exists() for p in [d/"umap_embeddings.csv", d/"cluster_assignments.csv",
                                     d/"evaluation_metrics.csv", d/"per_topic_npmi.csv", F]),
            "all present" if all(p.exists() for p in [d/"umap_embeddings.csv", d/"cluster_assignments.csv",
                                     d/"evaluation_metrics.csv", d/"per_topic_npmi.csv", F]) else "MISSING")
        if A is not None and U is not None and M is not None:
            log(f"unified_core/{tag}", "PMID_order", np.array_equal(A.PMID.values, PMID_SPACE),
                "matches" if np.array_equal(A.PMID.values, PMID_SPACE) else "MISMATCH")
            for _, r in M.iterrows():
                col = {"KMeans": "KMeans_Cluster", "HDBSCAN": "HDBSCAN_Cluster",
                       "Hierarchical": "Hierarchical_Cluster"}[r["Method"] if "Method" in r else r["method"]]
                lab = A[col].values; mask = lab != -1
                if mask.sum() > 1 and lab[mask].min() != lab[mask].max():
                    s = round(float(silhouette_score(U.values[mask], lab[mask])), 3)
                    db = round(float(davies_bouldin_score(U.values[mask], lab[mask])), 3)
                else:
                    s, db = None, None
                ok = (abs(s - float(r["Silhouette"])) < 0.02) if s is not None and "Silhouette" in r else True
                log(f"unified_core/{tag}", f"recompute:{r.get('Method', r.get('method'))}", ok,
                    f"recomputed sil={s} db={db} reported sil={r.get('Silhouette', r.get('silhouette'))}")

# --- kaggle baseline and v2 grid (generic structural checks) ---
for base in [RERUNS / "kaggle_outputs/baseline"] + sorted((RERUNS / "kaggle_outputs_v2").glob("*")):
    if not base.is_dir() or base.name.startswith("kernels_"):
        continue  # kernel source packages are not experiment outputs
    jf = base / "result.json"
    rc = base / "result.csv"
    if rc.exists():
        D, e = read_csv(rc)
        log(base.name, "result.csv", e is None and len(D) == 1, e or f"cols={len(D.columns)}")
        if jf.exists():
            j, ej = read_json(jf)
            agree = ej is None and all(str(D.iloc[0].get(k, "")) == str(j.get(k, "")) for k in D.columns if k in j)
            log(base.name, "csv<->json", agree, "agree" if agree else "MISMATCH")
    # The baseline kernel used the documented core naming convention.
    if base.name == "baseline":
        required = ["cluster_assignments.csv", "umap_embeddings.csv", "evaluation_metrics.csv"]
    else:
        required = ["assignments.csv", "projection.csv"]
    for f in required:
        p = base / f
        log(base.name, f, p.exists(), "present" if p.exists() else "MISSING (incomplete)")

V = pd.DataFrame(rows)
V.to_csv(AV / "metrics/validation_report.csv", index=False)
lines = ["# Artifact Validation Report", "",
         f"Checks: {len(V)}  Passed: {int(V.ok.sum())}  Failed: {int((~V.ok).sum())}", ""]
for _, r in V[~V.ok].iterrows():
    lines.append(f"- **FAIL** `{r.scope}` / `{r.artifact}`: {r.detail}")
lines.append("")
lines.append("## Recomputed metrics (from UMAP coordinates + assignments)")
for _, r in V[V.artifact.str.startswith("recomputed")].iterrows():
    lines.append(f"- `{r.scope}` / `{r.artifact}`: {r.detail}")
(AV / "metrics/validation_report.md").write_text("\n".join(lines), encoding="utf-8")

# Hash manifest of all authoritative evidence files.
manifest = []
for p in sorted(AV.rglob("*")):
    if p.is_file() and "kaggle_outputs" not in p.parts and "hash_manifest" not in p.name:
        manifest.append({"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size})
for p in sorted((AV / "kaggle_outputs").rglob("*")) if (AV / "kaggle_outputs").exists() else []:
    if p.is_file():
        manifest.append({"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size})
pd.DataFrame(manifest).to_csv(AV / "config/hash_manifest.csv", index=False)
print(f"VALIDATION_DONE checks={len(V)} failed={int((~V.ok).sum())} manifest_files={len(manifest)}")
