# Third-party notices

BioDKM depends on, or refers to, third-party material that keeps its own terms. None of it is relicensed by this repository.

| Component | Use in BioDKM | Terms |
|---|---|---|
| Python dependencies (NumPy, pandas, SciPy, scikit-learn, NLTK, matplotlib, networkx, PyMuPDF, lxml and others in `environments/maintained-cpu-win-amd64-py315.lock.txt`) | Installed from PyPI; not redistributed | Each package's own license |
| Historical runtime dependencies (PyTorch, Transformers, umap-learn, hdbscan, BERTopic) | Recorded in `environments/`; not redistributed | Each package's own license |
| Pretrained encoders (BioBERT, PubMedBERT, SciBERT, Sentence-MiniLM) | Loaded by frozen workers at pinned revisions; weights not redistributed | Terms on each model card |
| NLTK English stop-word list | Downloaded on request by `biodkm prepare-text` and verified against `environments/nltk_stopwords_resource.json` | NLTK data terms |
| MeSH 2024 descriptor release (NLM) | Distributed in the dataset repository for MeSH verification | NLM terms: <https://www.nlm.nih.gov/databases/download/terms_and_conditions.html> |
| PubMed titles and abstracts | Not redistributed; retrievable by PMID under NCBI policies | Publisher and author rights; NCBI policies |
| Elsevier CAS LaTeX templates | Not included | LPPL; obtain from <https://ctan.org/pkg/els-cas-templates> |

MeSH data courtesy of the U.S. National Library of Medicine. NLM does not endorse BioDKM.
