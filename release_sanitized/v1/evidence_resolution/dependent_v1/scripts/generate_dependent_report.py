"""Generate DEPENDENT_EXPERIMENT_RECOMPUTATION_REPORT.md from verified artifacts."""
from pathlib import Path
import pandas as pd

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
D = ROOT / "evidence_resolution/dependent_v1"
MET = D / "metrics"
REPORT = ROOT / "DEPENDENT_EXPERIMENT_RECOMPUTATION_REPORT.md"

def md(df, cols=None, n=None):
    d = df[cols] if cols else df
    if n: d = d.head(n)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |",
             "|" + "|".join("---" for _ in d.columns) + "|"]
    for _, r in d.iterrows():
        vals = []
        for c in d.columns:
            v = r[c]
            if pd.isna(v): vals.append("undefined")
            elif isinstance(v, float): vals.append(f"{v:.4f}")
            else: vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)

def csv(name):
    p = MET / name
    return pd.read_csv(p) if p.exists() else None

L=[]; A=L.append
A("# Dependent Experiment Recomputation Report — BioDKM")
A("")
A("**Date:** 2026-11-30  ")
A("**Authoritative primary source:** `evidence_resolution/authoritative_v1/`  ")
A("**Dependent evidence:** `evidence_resolution/dependent_v1/`  ")
A("**Manuscript/figures:** not modified or regenerated in this stage.")
A("")
A("---")
A("")
A("## 1. Scope and frozen protocol")
A("")
A("All results below are derived from the frozen authoritative primary runs. Core "
  "experiments were **not** repeated to obtain better results. Successful and "
  "unsuccessful outcomes are preserved. GPU work used the 16 authorized `.env` "
  "API configurations through Kaggle CLI; credentials were never printed or "
  "written to artifacts. Local Python was used for lightweight derivation and "
  "statistical calculations, reusing verified embeddings where appropriate.")
A("")

A("## 2. Task 1 — Repaired dimensionality experiments")
A("")
dim = csv("dimensionality_ablation_authoritative.csv")
if dim is not None: A(md(dim))
A("")
A("The four incomplete GPU `dim*` kernels were rerun on Kaggle Tesla T4 with the "
  "pinned worker and a corrected projection save. All four now carry PMID-keyed "
  "`assignments`, full-dimensional `umap` projections, `result.csv/json`, features "
  "and logs; their topic counts and silhouettes exactly reproduce the original "
  "GPU measurements (verified in `dependent_validation_report.csv`). The eight "
  "artifact-validation failures are resolved.")
A("")

A("## 3. Task 2 — Matched-core and full-coverage noise ablations")
A("")
ab = csv("noise_ablation_authoritative.csv")
if ab is not None:
    A(md(ab, ["scope", "config", "n_docs", "n_clusters", "silhouette", "davies_bouldin", "mean_npmi"]))
A("")
A("All configurations use the authoritative 132-topic TF-IDF HDBSCAN partition "
  "(9,813 core / 4,251 noise) with document–label alignment verified by PMID "
  "order. Matched-core configurations compare on the identical 9,813 documents "
  "with K=132 cardinality matched; full-coverage configurations use all 14,064 "
  "documents. Soft k-NN coverage assigns every document to the nearest HDBSCAN "
  "core centroid. No historical ablation values were reused.")
A("")

A("## 4. Task 3 — Coherence, cluster sizes and topic tables")
A("")
cs = csv("topic_coherence_summary_dependent.csv")
if cs is not None: A(md(cs))
A("")
A("Per-topic NPMI, exact top-15 source keywords and cluster-size distributions for "
  "all five representations are saved in `exact_source_keywords_dependent.csv`, "
  "`cluster_size_distributions_dependent.csv`, `macro_topic_interpretations_dependent.csv` "
  "and `micro_topic_rankings_dependent.csv`. Macro labels are derived from top-3 "
  "TF-IDF keywords and are explicitly **not clinically validated**; micro rankings "
  "are ordered by measured NPMI with verbatim source keywords and sizes.")
A("")

A("## 5. Task 4 — External alignment, MeSH grounding, affinity and bridge topics")
A("")
al = csv("external_alignment_authoritative.csv")
if al is not None: A(md(al.query("scope=='full_corpus'"), ["representation","method","n_docs","n_clusters","ARI","NMI","V_measure","purity"]))
A("")
mesh = csv("mesh_grounding_authoritative.csv")
if mesh is not None:
    A(""); A("### 5.1 MeSH grounding")
    A(""); A(md(mesh, ["representation","n_topics","total_keywords","matched_keywords","mapping_rate","mean_tree_depth","median_tree_depth","max_tree_depth"]))
A("")
A("**Limitation retained:** retrieval-category labels are reconstructed from the "
  "eight query blocks in `notebooks/API.ipynb` using verified collection order and "
  "per-query counts (PMID boundary jumps confirm the block boundaries). They are "
  "not curated clinical labels; ARI/NMI/purity are hypothesis-generating. The "
  "curated MeSH thesaurus from the archived exp7 script is reused verbatim; TF-IDF "
  "mapping rate 0.3859 reproduces the archived value exactly.")
A("")
A("The 8×8 disease-affinity matrices are computed from HDBSCAN topic occupancy over "
  "reconstructed categories. Bridge topics require ≥10% presence in ≥3 categories "
  "and are marked hypothesis-generating. The historical all-affinity-1.0 "
  "bridge-cluster evidence from exp8 was **excluded**, not reused or repaired.")
A("")

A("## 6. Task 5 — Stability, agreement, sensitivity and statistics")
A("")
st = csv("subsampling_stability_authoritative.csv")
if st is not None:
    A("### 6.1 Repeated subsampling stability (10 folds, 80% documents)")
    A("")
    A(md(st.groupby(["representation","method"])[["ARI","AMI"]].mean().round(4).reset_index()))
A("")
pr = csv("cross_representation_ari_ami.csv")
if pr is not None:
    A(""); A("### 6.2 Full-partition agreement (authoritative representations only)")
    A(""); A(md(pr))
A("")
sn = csv("sentinel_topic_replication.csv")
if sn is not None:
    A(""); A("### 6.3 Sentinel-topic replication (exploratory)")
    A(""); A(f"Top-10 NPMI topics per representation; replicated if max keyword Jaccard ≥ 0.3: "
             f"**{int(sn['replicated_jaccard_ge_0.3'].sum())} / {len(sn)}** sentinels.")
A("")
se = csv("hyperparameter_sensitivity_dependent.csv")
if se is not None:
    A(""); A("### 6.4 Hyperparameter sensitivity")
    A(""); A(md(se))
A("")
bs = csv("bootstrap_intervals_dependent.csv")
if bs is not None:
    A(""); A("### 6.5 Bootstrap intervals")
    A(""); A(md(bs, ["representation","metric","level","n_obs","n_boot","estimate","ci_low","ci_high"]))
A("")
ef = csv("effect_sizes_multiplicity_adjusted.csv")
if ef is not None:
    A(""); A("### 6.6 Effect sizes and multiplicity-adjusted comparisons")
    A(""); A(md(ef, ["rep_a","rep_b","cohens_d","p_raw","p_holm","significant_holm_0.05"]))
A("")
A("**Evidence class:** topic-level NPMI tests are exploratory (topics are not "
  "independent replicates). Document-level silhouette bootstrap and 10-fold "
  "subsampling are internal stability evidence, not independent cohort "
  "replication. Subsampling held the authoritative projection fixed; projection "
  "re-fit stability was not assessed and remains a limitation.")
A("")

A("## 7. Task 6 — LDA, BERTopic and word intrusion")
A("")
for name, path, cols in [
    ("LDA (k=132, authoritative downstream)", D/"comparator_outputs/lda/metrics_lda.csv", None),
    ("BERTopic 0.17.3 (genuine package; authoritative BioBERT embeddings reused; UMAP/HDBSCAN pinned)", D/"comparator_outputs/bertopic_local/metrics_bertopic.csv", None)]:
    if path.exists():
        A(f"### {name}"); A(""); A(md(pd.read_csv(path), cols)); A("")
    else:
        A(f"### {name}"); A(""); A("_Not available._"); A("")
A("The BERTopic comparator was executed locally with the genuine `bertopic==0.17.3` "
  "package, reusing the byte-verified authoritative BioBERT embeddings (no GPU "
  "recomputation required). A Kaggle BERTopic kernel was pushed but remained queued "
  "and was withdrawn; the pushed script is preserved as an unsuccessful/withdrawn "
  "configuration, not as experimental evidence.")
A("")
A("No independent, non-circular word-intrusion protocol could be established: "
  "automated intruder selection from the same corpus/model is circular and the "
  "historical simulated trials were already excluded. The word-intrusion "
  "experiment is therefore **not retained** as evidence in this stage.")
A("")

A("## 8. Task 7 — Genuine scalability")
A("")
sc = D / "kaggle_outputs/scalability/scalability_timings.csv"
if sc.exists():
    A(md(pd.read_csv(sc)))
A("")
A("Measured on Kaggle Tesla T4 with the pinned BioBERT model and documented UMAP/"
  "HDBSCAN settings. Timings are separated by stage; every row is a real measured "
  "run at that corpus size. No estimated timings or extrapolated slopes are included.")
A("")

A("## 9. Validation outcomes")
A("")
v = csv("dependent_validation_report.csv")
if v is not None:
    A(f"Automated checks: **{len(v)}**, passed **{int(v.ok.sum())}**, failed "
      f"**{int((~v.ok).sum())}**. Detail: `metrics/dependent_validation_report.csv`.")
    A("")
    for _, r in v[~v.ok].iterrows(): A(f"- **FAIL** `{r['artifact']}`: {r['detail']}")
A("")
A("Undefined metrics are recorded as `undefined` (e.g., silhouette with a single "
  "cluster), missing observations as absent rows, and genuine zeros as `0`. Hashes "
  "are in `config/dependent_hash_manifest.csv`; source mappings in "
  "`config/dependent_source_mapping.csv`.")
A("")

A("## 10. Remaining limitations")
A("")
A("- Retrieval-category labels are reconstructed, not curated; MeSH grounding is "
  "keyword-thesaurus matching, not document-level MeSH annotation.")
A("- Subsampling stability holds the projection fixed; no independent external "
  "cohort or acute/clinical label set is available, so no replication-level "
  "inference is claimed.")
A("- Topic-level bootstrap and Holm tests treat topics as observations and are "
  "exploratory only; the very small PubMedBERT/SciBERT topic counts give wide intervals.")
A("- Word intrusion is excluded for circularity; no human adjudication was performed.")
A("- The manuscript tree and some `results/` files were already deleted/modified in "
  "the working tree before this work; that pre-existing state was not altered.")
A("")

A("## 11. Recommended manuscript tables and figures (not generated here)")
A("")
A("- **Table:** authoritative representation comparison (§4 topic-coherence summary) "
  "with topic counts, coverage, silhouette, DB, NPMI and trustworthiness.")
A("- **Table:** matched-core vs full-coverage ablation (§3) replacing historical "
  "131-topic ablation values.")
A("- **Table:** MeSH grounding and reconstructed retrieval alignment (§5) with "
  "explicit reconstructed-label footnote.")
A("- **Table:** stability and multiplicity-adjusted comparisons (§6) with evidence-class labels.")
A("- **Table:** genuine staged scalability (§8).")
A("- **Figure:** dimensionality ablation (2/5/10/20/50) and sensitivity overview; "
  "topic-size distributions for the five representations.")
A("- **Exclude:** all historical exp6 synthetic bootstrap/p-values, exp12 estimated "
  "slopes, exp13 simulated word intrusion, exp8 degenerate bridge clusters, and "
  "any 116/80-topic lineage values.")
A("")
A("---")
A("")
A("All new evidence is versioned under `evidence_resolution/dependent_v1/` with "
  "reproducible scripts, logs, configs, hashes and explicit source mappings. No "
  "manuscript file or publication figure was modified.")
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"REPORT_WRITTEN lines={len(L)}")
