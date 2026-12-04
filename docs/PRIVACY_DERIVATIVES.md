# Privacy-sanitized copies of frozen files

Some frozen producers, logs and the acquisition notebook contained workstation paths or a personal contact address. The public release carries privacy-sanitized copies of these files.

**What changed in the copies:**
* **Python files:** a single repository-root literal was replaced with a file-relative path.
* **Logs and data files:** workstation path metadata was replaced.
* **Acquisition notebook:** the contact address and cell outputs were removed.

No scientific value was changed, and no historical run was re-executed to validate the copies.

**How they are identified in `release/ARTIFACT_SHA256_MANIFEST.csv`:**
* `sanitization_version` is `privacy-v1`.
* `original_sha256` holds the hash of the unchanged private original.
* `sha256` holds the hash of the published copy.

`release_sanitized/v1/` contains browsable copies of the sanitized producers. Their executable location is the original logical path, which `tools/artifacts.py` restores. Do not run them from `release_sanitized/v1/`.
