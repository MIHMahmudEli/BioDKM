"""Explicit repository discovery and JSON configuration; no CWD mutation."""
from pathlib import Path
import json

TAGS = ("tfidf", "biobert", "pubmedbert", "scibert", "minilm")
METHODS = ("KMeans", "HDBSCAN", "Hierarchical")

def _is_evidence_checkout(candidate):
    # Saved-evidence checks do not require redistribution of manuscript source.
    return (candidate/'evidence_resolution').is_dir() and (
        (candidate/'Paper/main.tex').is_file() or
        (candidate/'configs/primary_recorded.json').is_file())

def repository_root(root=None):
    if root is not None:
        candidate=Path(root).expanduser().resolve()
        if not _is_evidence_checkout(candidate):
            raise ValueError('Not a BioDKM evidence checkout')
        return candidate
    for candidate in (Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents):
        if _is_evidence_checkout(candidate):return candidate
    raise FileNotFoundError('Supply --root for an installed package outside the checkout')

def load_config(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        config=json.load(stream)
    if not isinstance(config,dict):raise ValueError('Configuration must be a JSON object')
    return config

def primary_paths(root,tag):
    if tag not in TAGS:raise ValueError(f'Unknown primary representation: {tag}')
    base=repository_root(root)/'evidence_resolution/authoritative_v1/kaggle_outputs'/tag
    return {name:base/f'{name}_{tag}.{ext}' for name,ext in
            [('assignments','csv'),('topic_keywords','csv'),('umap','csv'),('features','npy'),('summary','json')]}
