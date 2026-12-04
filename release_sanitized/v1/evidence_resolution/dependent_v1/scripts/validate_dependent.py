"""Validate every dependent artifact against its source; write manifest + mappings."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
D = ROOT / "evidence_resolution/dependent_v1"
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
MET = D / "metrics"
rows = []
def log(name, ok, detail):
    rows.append({"artifact": name, "ok": bool(ok), "detail": str(detail)[:400]})

def load(p):
    try: return pd.read_csv(p), None
    except Exception as e: return None, repr(e)

# Core derived tables
for f, minrows in [("noise_ablation_authoritative.csv", 10),
                   ("topic_coherence_summary_dependent.csv", 15),
                   ("cluster_size_distributions_dependent.csv", 100),
                   ("exact_source_keywords_dependent.csv", 300),
                   ("macro_topic_interpretations_dependent.csv", 25),
                   ("micro_topic_rankings_dependent.csv", 30),
                   ("external_alignment_authoritative.csv", 30),
                   ("mesh_grounding_authoritative.csv", 5),
                   ("bridge_topics_authoritative.csv", 100),
                   ("subsampling_stability_authoritative.csv", 150),
                   ("cross_representation_ari_ami.csv", 30),
                   ("sentinel_topic_replication.csv", 36),
                   ("bootstrap_intervals_dependent.csv", 10),
                   ("effect_sizes_multiplicity_adjusted.csv", 10)]:
    df, e = load(MET / f)
    log(f, e is None and len(df) >= minrows, e or f"rows={len(df)} cols={len(df.columns)} NaN={int(df.isna().sum().sum())}")

# Ablation alignment against authoritative source
A = pd.read_csv(AV / "tfidf/assignments_tfidf.csv")
ab, e = load(MET / "noise_ablation_authoritative.csv")
core = ab.query("config=='HDBSCAN core (132 topics)'").iloc[0]
log("ablation_core_match", int(core.n_docs) == int((A.HDBSCAN_Cluster != -1).sum()),
    f"ablation={core.n_docs} source={int((A.HDBSCAN_Cluster != -1).sum())}")
log("ablation_topic_match", int(core.n_clusters) == len(set(A.HDBSCAN_Cluster[A.HDBSCAN_Cluster != -1])),
    "132 authoritative topics")

# Repaired dim kernels: PMID-keyed artifacts + metric agreement with original v2
for tag in ["dim5", "dim10", "dim20", "dim50"]:
    d = D / "kaggle_outputs" / tag
    assign, e1 = load(d / f"assignments_{tag}.csv")
    proj, e2 = load(d / f"umap_{tag}.csv")
    res, e3 = load(d / "result.csv")
    ok = e1 is None and e2 is None and e3 is None and len(assign) == 14064 and len(proj) == 14064
    if ok:
        ok = np.array_equal(assign.PMID.values, A.PMID.values) and proj.shape[1] == int(tag[3:])
    log(f"{tag}_repaired", ok,
        e1 or e2 or e3 or f"rows={len(assign)} proj_cols={list(proj.columns)[:3]}... topics={res.n_topics.iloc[0]}")
    src = ROOT / "evidence_resolution/reruns/kaggle_outputs_v2" / tag / "result.csv"
    if src.exists() and e3 is None:
        o = pd.read_csv(src).iloc[0]
        log(f"{tag}_original_metric_agreement",
            int(res.n_topics.iloc[0]) == int(o.n_topics) and abs(float(res.silhouette.iloc[0]) - float(o.silhouette)) < 1e-6,
            f"new={res.n_topics.iloc[0]}/{res.silhouette.iloc[0]} original={o.n_topics}/{o.silhouette}")

# Scalability: genuine staged timings, no estimates
sc, e = load(D / "kaggle_outputs/scalability/scalability_timings.csv")
log("scalability", e is None and len(sc) == 5 and (sc[["feature_seconds","umap_seconds","hdbscan_seconds"]] > 0).all().all(),
    e or f"sizes={list(sc.N)} total={list(sc.total_seconds)}")

# MeSH agreement with archived exp7 (TF-IDF rate) and ontology size
mesh, e = load(MET / "mesh_grounding_authoritative.csv")
tf = mesh.query("representation=='tfidf'").iloc[0]
log("mesh_tfidf_reproduces_exp7", abs(float(tf.mapping_rate) - 0.3859) < 1e-4, f"rate={tf.mapping_rate}")

# Bootstrap CI contains estimate; Holm monotonic
b, _ = load(MET / "bootstrap_intervals_dependent.csv")
log("bootstrap_ci_bounds", bool((b.ci_low <= b.estimate).all() and (b.estimate <= b.ci_high).all()), "all estimates inside CI")
s, _ = load(MET / "effect_sizes_multiplicity_adjusted.csv")
log("holm_monotonic", bool((s.sort_values('p_raw').p_holm.diff().dropna() >= -1e-12).all()), "Holm step-down monotone")

# Comparators
for rep, folder in [("lda", "comparator_outputs/lda"), ("bertopic", "comparator_outputs/bertopic_local")]:
    d = D / folder
    m, e = load(d / ("metrics_lda.csv" if rep == "lda" else "metrics_bertopic.csv"))
    log(f"{rep}_metrics", e is None and m is not None and len(m) >= 1, e or f"rows={len(m)}")
    af, e2 = load(d / f"assignments_{rep}.csv")
    log(f"{rep}_assignments", e2 is None and len(af) == 14064, e2 or f"rows={len(af) if af is not None else 0}")

V = pd.DataFrame(rows)
V.to_csv(MET / "dependent_validation_report.csv", index=False)
fail = V[~V.ok]
(D / "logs/dependent_validation_report.md").write_text(
    f"# Dependent Validation\n\nChecks: {len(V)} Passed: {int(V.ok.sum())} Failed: {len(fail)}\n\n"
    + "\n".join(f"- {'PASS' if r.ok else 'FAIL'} `{r.artifact}`: {r.detail}" for _, r in V.iterrows()),
    encoding="utf-8")

# Hash manifest over all dependent files
man = []
for p in sorted(D.rglob("*")):
    if p.is_file() and "hash_manifest" not in p.name and not any(str(q).startswith(".venv") for q in p.parts):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
        man.append({"path": str(p.relative_to(ROOT)), "sha256": h.hexdigest(), "bytes": p.stat().st_size})
pd.DataFrame(man).to_csv(D / "config/dependent_hash_manifest.csv", index=False)

# Explicit source mappings
smap = [
 ("noise ablation", "authoritative_v1/kaggle_outputs/tfidf/{features,umap,assignments,metrics}_tfidf.*", "matched-core + full-coverage ablations"),
 ("topic tables", "authoritative_v1/kaggle_outputs/*/topic_keywords_*.csv; cluster_sizes_*.csv", "coherence, macro/micro, exact keywords"),
 ("external alignment", "authoritative_v1/kaggle_outputs/*/assignments_*.csv + data/pubmed_dataset.csv + notebooks/API.ipynb query order", "reconstructed retrieval categories"),
 ("MeSH grounding", "authoritative topic keywords + kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py MESH_DATABASE", "curated thesaurus reused verbatim"),
 ("affinity/bridge", "authoritative HDBSCAN assignments + reconstructed categories", "topic occupancy cosine; historical invalid bridges excluded"),
 ("stability/ARI/AMI", "authoritative assignments + UMAP coordinates", "10-fold 80% resampling; cross-representation only"),
 ("bootstrap/stats", "authoritative per-topic NPMI + UMAP/assignments", "topic-level exploratory; document-level silhouette"),
 ("dim repairs", "dependent_v1/kaggle_outputs/dim{5,10,20,50} + original v2 result.csv", "GPU rerun, pinned protocol"),
 ("scalability", "dependent_v1/kaggle_outputs/scalability/scalability_timings.csv", "genuine staged Kaggle T4 timings"),
 ("LDA", "data/pubmed_dataset.csv + authoritative protocol", "sklearn LDA k=132"),
 ("BERTopic", "authoritative_v1/biobert/features_biobert.npy (verified embeddings) + genuine bertopic 0.17.3", "local cross-check reusing verified embeddings; Kaggle kernel withdrawn while queued (superseded, not an experimental outcome)"),
 ("word intrusion", "EXCLUDED", "no independent non-circular protocol; historical simulated trials excluded"),
]
pd.DataFrame(smap, columns=["output_group", "source_artifacts", "derivation"]).to_csv(
    D / "config/dependent_source_mapping.csv", index=False)
print(f"DEPENDENT_VALIDATION_DONE checks={len(V)} failed={len(fail)} files={len(man)}")
