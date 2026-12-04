"""External retrieval alignment, MeSH grounding, disease affinity and bridge topics.

Primary source: authoritative_v1/kaggle_outputs/* assignments + topic_keywords.
Labels are RECONSTRUCTED from the 8 retrieval-query blocks in notebooks/API.ipynb
(verified collection order and per-query counts); they are not curated clinical
labels. Historical invalid bridge evidence is excluded, never reused.
"""
import ast, json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_completeness_v_measure)

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
D = ROOT / "evidence_resolution/dependent_v1"
MET = D / "metrics"
raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
assert len(raw) == 14065

# Retrieval blocks in the exact collection order of notebooks/API.ipynb.
QUERIES = [("diabetes mellitus", 1922), ("cancer neoplasm", 1951),
           ("cardiovascular disease", 1722), ("neurological disorders", 1586),
           ("stroke cerebrovascular", 1880), ("hypertension blood pressure", 1747),
           ("Alzheimer disease dementia", 1753), ("Parkinson disease", 1504)]
assert sum(n for _, n in QUERIES) == 14065
cat = np.empty(len(raw), dtype=object)
pos = 0
for name, n in QUERIES:
    cat[pos:pos+n] = name
    pos += n
assert pos == 14065
# Verify boundary against observed PMID increases (collection-order evidence).
pm = raw.PMID.values
increases = np.where(np.diff(pm) > 0)[0]
boundaries = np.cumsum([n for _, n in QUERIES])[:-1] - 1
assert all(b in increases for b in boundaries), (boundaries, increases)
# Map categories onto the 14,064 cleaned documents by PMID (correct alignment).
import nltk
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
keep = [i for i, t in enumerate(raw.Abstract) if clean(t)]
cat_by_pmid = dict(zip(raw.PMID.values, cat))

TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]
COL = {"KMeans": "KMeans_Cluster", "HDBSCAN": "HDBSCAN_Cluster", "Hierarchical": "Hierarchical_Cluster"}

align_rows, mesh_rows, mesh_cat_rows, bridge_rows = [], [], [], []
affinity = {}

# --- MeSH database reused verbatim from the archived exp7 script (curated KB) ---
src = (ROOT / "kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py").read_text(encoding="utf-8")
tree = ast.parse(src)
MESH = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MESH_DATABASE" for t in node.targets):
        MESH = ast.literal_eval(node.value)
assert MESH and len(MESH) > 100, len(MESH) if MESH else 0

def mesh_match(w):
    w = w.lower().strip()
    if w in MESH:
        return MESH[w]
    for term, val in MESH.items():
        if term in w or w in term:
            return val
    return None

def cat_code(tree_num):
    return tree_num.split(".")[0][0] if "." in tree_num else tree_num[0]

CATNAMES = {c: i for i, (c, _) in enumerate(QUERIES)}

for tag in TAGS:
    d = AV / tag
    A = pd.read_csv(d / f"assignments_{tag}.csv")
    K = pd.read_csv(d / f"topic_keywords_{tag}.csv")
    assert np.array_equal(A.PMID.values, raw.PMID.values[keep]), "PMID order mismatch"
    core = A.HDBSCAN_Cluster.values != -1
    labels_cat = np.array([CATNAMES[cat_by_pmid[p]] for p in A.PMID.values])
    for method, col in COL.items():
        lab = A[col].values
        for scope, mask in [("full_corpus", np.ones(len(A), bool)), ("core_subset", core)]:
            h, c, v = homogeneity_completeness_v_measure(labels_cat[mask], lab[mask])
            n_clust = int(len(set(lab[mask]) - {-1}))
            purity = float(sum(np.bincount(labels_cat[mask][lab[mask] == cl]).max()
                               for cl in set(lab[mask]) - {-1}) / mask.sum())
            align_rows.append({"representation": tag, "method": method, "scope": scope,
                               "n_docs": int(mask.sum()), "n_clusters": n_clust,
                               "ARI": round(float(adjusted_rand_score(labels_cat[mask], lab[mask])), 4),
                               "NMI": round(float(normalized_mutual_info_score(labels_cat[mask], lab[mask])), 4),
                               "homogeneity": round(float(h), 4), "completeness": round(float(c), 4),
                               "V_measure": round(float(v), 4),
                               "purity": round(purity, 4),
                               "label_source": "reconstructed retrieval blocks (API.ipynb collection order)",
                               "limitation": "labels reconstructed from query collection order; not curated MeSH clinical labels"})
    # MeSH grounding on exact source keywords
    sub = K[K.method == "HDBSCAN"]
    total = matched = 0; depths = []; ccounts = {k: 0 for k in ["C", "D", "A", "E", "G", "other"]}
    for _, r in sub.iterrows():
        for w in [x.strip() for x in str(r["top15_tfidf"]).split(",")]:
            total += 1
            m = mesh_match(w)
            if m:
                matched += 1; depths.append(m[3]); code = cat_code(m[1])
                ccounts[code if code in ccounts else "other"] += 1
    mesh_rows.append({"representation": tag, "n_topics": int(len(sub)),
                      "total_keywords": total, "matched_keywords": matched,
                      "mapping_rate": round(matched/total, 4) if total else None,
                      "mean_tree_depth": round(float(np.mean(depths)), 3) if depths else None,
                      "median_tree_depth": float(np.median(depths)) if depths else None,
                      "max_tree_depth": int(np.max(depths)) if depths else None,
                      "ontology_source": "MESH_DATABASE in kaggle_experiments/exp7_mesh_ontology (curated 2024 thesaurus)",
                      "matching": "exact then substring fallback, identical to archived exp7"})
    mesh_cat_rows.append({"representation": tag, **ccounts})

    # Disease affinity from HDBSCAN topic occupancy over reconstructed categories
    lab = A.HDBSCAN_Cluster.values
    cores = sorted(set(lab[core]))
    occ = np.zeros((len(cores), len(QUERIES)), dtype=float)
    for i, c in enumerate(cores):
        idx = np.where(core & (lab == c))[0]
        occ[i] = np.bincount(labels_cat[idx], minlength=len(QUERIES)) / len(idx)
    aff = np.corrcoef(occ.T)  # 8x8 disease-by-disease affinity from topic occupancy
    affinity[tag] = aff
    pd.DataFrame(aff, index=[n for n, _ in QUERIES],
                 columns=[n for n, _ in QUERIES]).to_csv(MET / f"disease_affinity_{tag}.csv")

    # Bridge topics: substantial presence (>=10%) in >=3 reconstructed categories
    for i, c in enumerate(cores):
        frac = occ[i]
        strong = np.where(frac >= 0.10)[0]
        if len(strong) >= 3:
            kw = K[(K.method == "HDBSCAN") & (K.cluster == c)]
            top = kw.top15_tfidf.iloc[0] if len(kw) else ""
            bridge_rows.append({"representation": tag, "cluster": int(c),
                                "n_docs": int((core & (lab == c)).sum()),
                                "n_strong_categories": int(len(strong)),
                                "strong_categories": "; ".join(QUERIES[j][0] for j in strong),
                                "category_entropy": round(float(-np.sum(frac*np.log(frac+1e-12))), 4),
                                "top15_exact_source_keywords": top,
                                "label_source": "reconstructed retrieval blocks",
                                "status": "hypothesis-generating only",
                                "excluded_historical_evidence": "exp8 degenerate all-affinity-1.0 bridges excluded"})

pd.DataFrame(align_rows).to_csv(MET / "external_alignment_authoritative.csv", index=False)
pd.DataFrame(mesh_rows).to_csv(MET / "mesh_grounding_authoritative.csv", index=False)
pd.DataFrame(mesh_cat_rows).to_csv(MET / "mesh_category_counts_authoritative.csv", index=False)
bd = pd.DataFrame(bridge_rows)
bd.to_csv(MET / "bridge_topics_authoritative.csv", index=False)
print("ALIGNMENT_MESH_NETWORK_DONE")
print(pd.DataFrame(mesh_rows).to_string(index=False))
print("bridge rows", len(bd), "affinity matrices", len(affinity))
