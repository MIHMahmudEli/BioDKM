# External inputs

Some reproduction steps need inputs that are not redistributed. This page explains how they can be obtained and what remains exact.

## Corpus

| Property | Value |
|---|---|
| Records retrieved | 14,065 PubMed records |
| Records analyzed | 14,064 |
| Size | 27,041,063 bytes |
| SHA-256 | `6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627` |

The dataset repository releases PMID-level retrieval categories (`data/provenance/pmid_retrieval_categories.csv`), not titles or abstracts.

1. **If you hold a lawfully obtained copy with this exact checksum**, pass it explicitly:

   ```text
   python tools/artifacts.py materialize --revision <REVISION> --destination RECONSTRUCTION --corpus PATH
   ```

   The tool rejects mismatched bytes and never downloads corpus text automatically.
2. **Otherwise**, rebuild a corpus from the released PMIDs through NCBI E-utilities, under NCBI policies (<https://www.ncbi.nlm.nih.gov/home/about/policies/>).
   - The analyzed file has the columns `PMID`, `Title` and `Abstract`, one row per PMID, in the row order of `data/provenance/pmid_retrieval_categories.csv`.
   - Fetch the records with `Entrez.efetch(db="pubmed", rettype="abstract", retmode="xml")`, as the acquisition notebook did. Keep one row per PMID and preserve the order.
   - Then verify the SHA-256 checksum. Only a byte-identical file counts as the analyzed snapshot.
   - Retrieving the records again does not necessarily recreate the historical corpus: PubMed records can be revised, withdrawn or re-serialized. A rebuilt file is a different snapshot unless its bytes match the checksum, and it may not reproduce the reported preprocessing and coherence values.
   - The historical acquisition notebook (`notebooks/API.ipynb` in the manifest) documents the original procedure. It reads `NCBI_EMAIL` from the environment.

The corpus copy formerly hosted in the dataset repository was removed in release 1.0.0 because its redistribution rights are unresolved.

## Feature matrices

Extracted feature matrices are not redistributed.
- **Not needed for** the public saved-evidence checks.
- **Needed for** matrix-dependent fidelity checks and for re-running projection and clustering.

No access on request is promised.

## Manuscript and templates

The manuscript is private until submission. The Elsevier CAS templates are available from <https://ctan.org/pkg/els-cas-templates> under the LPPL.
