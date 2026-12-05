# Reproducibility scope

## Environments

| Environment | Purpose | Record |
|---|---|---|
| Kaggle Tesla T4, Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, scikit-learn 1.6.1, umap-learn 0.5.12, hdbscan 0.8.44 | Primary feature extraction, projection and clustering; timing benchmark | `environments/historical-primary.recorded.txt`, `environments/authoritative_recorded.json` |
| Local CPU, separately recorded versions (for example scikit-learn 1.9.1) | Derived analyses: TF-IDF controls, LDA, stability refits, alignment, MeSH, statistics | Recorded with each output; per-run freezes are incomplete |
| Windows AMD64, CPython 3.15.2, 31 hash-locked packages | Maintained package and saved-evidence verification | `environments/maintained-cpu-win-amd64-py315.lock.txt` |

The CPU lock is for verification only. Do not substitute it into the historical experiments.

## Saved-evidence verification

Install as described in `README.md`, then:

```text
python tools/artifacts.py materialize --revision <DATASET_COMMIT> --destination RECONSTRUCTION --report artifacts.json
python tools/validate_public.py --root RECONSTRUCTION --report public-tests.json
python tools/public_evidence_checks.py --root RECONSTRUCTION --report public-evidence.json
python -m biodkm --root RECONSTRUCTION verify-primary
python -m biodkm --root RECONSTRUCTION reproduce-mesh --output-dir OUT
```

Expected results for release 1.0.1, from a clean installation of the lock file:

| Command | Expected result |
|---|---|
| Materialization | Every published artifact verifies by SHA-256 and byte length, and none is missing. Withheld rows are listed separately: the manuscript figures, the corpus placements, the restricted feature matrices and the files that are no longer redistributed. The command exits with code 0. |
| `validate_public.py` | 26 test methods: 20 passed, 6 skipped, no failures. Of the skips, three need the exact corpus, one needs withheld figure inputs and two need the private manuscript. Each skip records its reason in the report. |
| `public_evidence_checks.py` | 14,065 PMIDs; 140 signed affinities and 203 bridge topics recomputed from PMID-level provenance and saved assignments; 15 primary configurations; 75 timing runs inventoried |
| `verify-primary` | Recorded topic counts, document counts and coherence means for the 15 primary configurations |
| `reproduce-mesh` | The fixed MeSH decisions reproduced from the saved official 2024 descriptor release |

## What is not reproducible from the public release

| Reproduction | Missing input |
|---|---|
| Corpus-based preprocessing and coherence recomputation | The exact corpus snapshot (`docs/EXTERNAL_INPUT_ACCESS.md`) |
| Trustworthiness and other checks that need the feature matrices | The feature matrices (not redistributed) |
| Feature extraction, UMAP, clustering and timing re-execution | The corpus and the historical GPU environment |
| Manuscript figures, `figure-plan` and `build-manuscript` | The private manuscript sources |

No independent experimental replication, external validation or clinical validation is claimed.

## Frozen producers

The scripts and Kaggle workers under `evidence_resolution/` and the retained `kaggle_experiments/` files produced the reported results. They are kept byte-identical so that their recorded hashes remain valid. Some of them download the corpus by its original dataset-repository URL. That file was removed in release 1.0.0, so these downloads no longer work. The URL is left unchanged in the frozen code. To re-run such a worker, supply a lawfully obtained copy with the recorded checksum at the path the worker expects. Run them only in their recorded environments and with lawfully obtained inputs.
