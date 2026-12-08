# BioDKM

**BioDKM: An Unsupervised Framework for Biomedical Topic Discovery and Literature-Derived Disease Affinity Mapping**

Version 1.0.1. Code accompanying an unpublished manuscript; no journal acceptance or DOI is claimed.

BioDKM organizes biomedical abstracts into topics and evaluates how the result depends on the document representation, the clustering algorithm, topic granularity and document coverage. Five representations (TF-IDF, BioBERT, PubMedBERT, SciBERT, Sentence-MiniLM) are projected separately with UMAP and partitioned with KMeans, HDBSCAN and Ward, alongside LDA-derived clustering and BERTopic baselines. Topics are linked to reconstructed PubMed retrieval categories, to a versioned MeSH-linked dictionary, and to literature-derived category affinities. These affinities describe the composition of the retrieved literature; they are not clinical comorbidity or patient-level associations.

Research artifacts: <https://huggingface.co/datasets/MohsinElis/BioDKM> (release `v1.0.1`, dataset commit `181c8ad`). The earlier dataset release 1.0.0 remains available as tag `v1.0.0` (dataset commit `da89e89`).

## Contributions

- An auditable workflow linking PMID-keyed documents, representation-specific projections, partitions, keyword descriptors and category occupancies through checksummed artifacts.
- A comparison of five representations and three clustering algorithms, with LDA-derived clustering and BERTopic, reporting geometry, coherence, granularity, coverage and imbalance without discarding unfavorable configurations.
- Controlled TF-IDF comparisons at matched cardinality and matched retained documents, a full-coverage centroid repartition, and analyses of coherence weighting and undefined-pair conventions.
- Retrieval-category alignment, MeSH lexical grounding with a release-checked dictionary (MeSH 2024), and literature-derived affinity and bridge-topic mapping.
- Sensitivity, fixed-projection and projection-refit stability, selected lexical topic recovery, conditional statistics and measured computational cost.

## Repository layout

| Path | Contents |
|---|---|
| `src/biodkm/` | Maintained, import-safe package and `biodkm` command-line interface |
| `tests/` | Regression tests over saved evidence |
| `tools/` | Checksum-verified artifact materialization and public-only checks |
| `scripts/` | Thin entry points to the package |
| `configs/` | Recorded primary configuration and the figure registry (figure → producer → evidence) |
| `environments/` | Tested CPU lock file and recorded historical environments |
| `evidence_resolution/` | Frozen historical producers and Kaggle workers (executed once; kept byte-identical) |
| `kaggle_experiments/` | Legacy producers still referenced by retained code (original MeSH dictionary, historical assignments) |
| `release_sanitized/v1/` | Browsable privacy-sanitized copies of frozen producers (see `docs/PRIVACY_DERIVATIVES.md`) |
| `release/` | Release record and `ARTIFACT_SHA256_MANIFEST.csv` |
| `docs/` | Reproducibility scope and external-input procedure |

Maintained code (`src/`, `tools/`, `scripts/`) is the supported interface. Frozen producers document how the reported results were generated. They expect their original runtime environments and inputs, so do not run them to verify saved results.

## Installation

Tested on Windows AMD64 with CPython 3.15.2, using the hash-locked CPU environment. Other platforms are not certified.

```powershell
python -m venv ..\biodkm-venv
$py = (Resolve-Path ..\biodkm-venv\Scripts\python.exe).Path
& $py -m pip --isolated install --require-hashes --no-cache-dir -r environments/maintained-cpu-win-amd64-py315.lock.txt
& $py -m pip --isolated install --no-deps --no-build-isolation '.[reproduce,dev]'
& $py -m pip --isolated check
```

Use this environment's Python for all commands below.

## Verifying the saved evidence

Materialize the research artifacts into a copy of this checkout (`RECONSTRUCTION`). The tool downloads only the dataset files listed in the manifest from the immutable dataset revision, verifies every SHA-256 checksum and byte length, and reports withheld inputs separately.

```text
python tools/artifacts.py materialize --revision 181c8ad622200eb642e5e06e671b5fde11d2e979 --destination RECONSTRUCTION --report artifacts.json
python tools/validate_public.py --root RECONSTRUCTION --report public-tests.json
python tools/public_evidence_checks.py --root RECONSTRUCTION --report public-evidence.json
python -m biodkm --root RECONSTRUCTION verify-primary
```

What these commands check:

- the recorded primary metrics of the five representations;
- the 140 signed retrieval-category affinities and 203 bridge topics, from PMID-level provenance and saved assignments;
- the corrected MeSH dictionary against the official 2024 descriptor release, and its 5,835 keyword-occurrence comparisons;
- the 75-run timing inventory;
- regression tests that do not need withheld inputs. Tests that need the corpus or the private manuscript are reported as skipped, with their reason.

`python -m biodkm --root RECONSTRUCTION reproduce-mesh --output-dir OUT` reproduces the corrected MeSH decisions from the saved official source. `configs/figure_registry.json` maps every manuscript figure to its frozen producer and evidence files. The `figure-plan` and `build-manuscript` commands need the private manuscript and corpus, so they do not run from the public release. `python -m biodkm --help` lists all commands.

## Reproducibility scope

| Supported from the public release | Requires inputs that are not released |
|---|---|
| Checksum verification of every published artifact | Corpus-based preprocessing and coherence checks (exact corpus snapshot) |
| CPU recomputation of primary metrics, affinities, bridge topics and MeSH mappings from saved outputs | Feature extraction, UMAP, clustering and timing re-execution (corpus plus historical GPU environment) |
| Figure-to-evidence traceability (`configs/figure_registry.json`) | Rendering of manuscript figures that need the corpus or feature matrices |

The corpus (14,065 PubMed records; 14,064 analyzed) is identified by SHA-256 `6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627`. PubMed titles, abstracts and the extracted feature matrices are not redistributed. The released PMIDs allow retrieval from PubMed, but a new retrieval may differ from the analyzed snapshot. See `docs/REPRODUCIBILITY.md` and `docs/EXTERNAL_INPUT_ACCESS.md`.

## Scientific limitations

- **Evaluation design.** One query-defined corpus with an unrecorded retrieval period, reconstructed retrieval categories, and no expert thematic assessment or external validation.
- **Representations.** Encoders see a truncated 128-token window of cleaned text.
- **Partitions.** Conclusions depend on preprocessing, projection, seeds and HDBSCAN settings. PubMedBERT and SciBERT yield imbalanced three-topic partitions.
- **Affinities and statistics.** Affinities are compositional correlations, and the stability and statistical analyses rest on dependent observations.
- **MeSH grounding.** It is lexical only: 64 of 112 keys are eligible and the curated aliases lack independent expert review.
- **Timing.** Timings come from one Tesla T4 environment.

## License and attribution

- BioDKM-owned software: MIT (`LICENSE`).
- Eligible original research data, reconstructed retrieval provenance and original dictionary curation: CC BY 4.0 (`LICENSE-DATA.md`).
- Official MeSH material: original NLM terms.
- Third-party components: their own licenses (`THIRD_PARTY_NOTICES.md`).

`COMPONENT_LICENSE_MAP.csv` assigns a scope to every artifact. No license is granted for PubMed text, pretrained model weights or withheld material.

MeSH data courtesy of the U.S. National Library of Medicine. The included data are the historical MeSH 2024 release, and NLM does not endorse BioDKM.

## Citation

Cite the software with `CITATION.cff`. The accompanying manuscript is unpublished.
