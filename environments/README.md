# Environment specifications and evidence

`maintained-cpu-win-amd64-py315.lock.txt` is a genuine pip-resolved, hash-checked wheel specification, installed and tested on Windows AMD64 / CPython 3.15.2. It covers the maintained core, text resources, visualization, MeSH validation and development tools. All selected transitive distributions are pinned. It does not lock Python itself or TeX, and is not a Linux/GPU environment. `nltk_stopwords_resource.json` separately pins the required data resource.

`authoritative_recorded.json` remains the unchanged per-worker historical runtime index. Step 11A compared all five records directly with frozen worker summaries. `historical-primary.recorded.txt` is a readable inventory, explicitly not an installable lock. Model and tokenizer revisions remain in `configs/primary_recorded.json`; the executed worker passes the same pinned revision to both.

The primary Kaggle run records Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, scikit-learn 1.6.1, UMAP 0.5.12, HDBSCAN 0.8.44 and NumPy 2.1.3 on a Tesla T4. Official index records were accessible, including CUDA 13.0 CPython 3.13 torch wheels. Availability alone does not reconstruct the original image, transitive environment, drivers or scientific outputs. No historical GPU installation or new computation was performed.

LDA, BERTopic, local keyword extraction, window diagnostics and scalability retain distinct lineages. BERTopic's saved configuration records 0.17.3 and UMAP 0.6.0. Local text-window diagnostics record torch 2.15.0+cpu / transformers 5.22.1 / scikit-learn 1.9.1. The local figure record contains Python 3.15.2 / NumPy 2.5.4 / pandas 3.1.0; the tested maintained resolution instead installs NumPy 2.5.5 / pandas 3.1.2. These are not substituted into historical records.

The CPU suite and renderers reproduced the checked saved numerical evidence. This establishes a tested verification environment, not equivalence of newly fitted partitions across versions. Optional encoder/clustering extras were not installed. The compatibility matrix, source mapping, package-availability records, TeX input manifest and commands are in [Step 11A](../docs/audits/step11a/REPRODUCIBILITY_ENVIRONMENT_REPORT.md).

Original root requirements and older environment notes remain archived. No historical manifest was rewritten and no complete historical lock was invented.
