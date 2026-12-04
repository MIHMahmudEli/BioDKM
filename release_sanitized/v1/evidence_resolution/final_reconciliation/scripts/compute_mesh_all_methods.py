"""MeSH grounding for all representations x algorithms from authoritative keywords."""
import ast
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
src = (ROOT/"kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py").read_text(encoding="utf-8")
tree = ast.parse(src)
MESH = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t,"id",None)=="MESH_DATABASE" for t in node.targets):
        MESH = ast.literal_eval(node.value)
assert MESH and len(MESH)>100

def match(w):
    w=w.lower().strip()
    if w in MESH: return MESH[w]
    for term,val in MESH.items():
        if term in w or w in term: return val
    return None

def code(tree_num):
    return tree_num.split(".")[0][0] if "." in tree_num else tree_num[0]

rows=[]
for tag,rep in [("tfidf","TF-IDF"),("biobert","BioBERT"),("pubmedbert","PubMedBERT"),
                ("scibert","SciBERT"),("minilm","Sentence-MiniLM")]:
    K=pd.read_csv(AV/tag/f"topic_keywords_{tag}.csv")
    for method in ["KMeans","HDBSCAN","Hierarchical"]:
        g=K[K.method==method]
        total=matched=0; depths=[]; matched_terms=set(); cats={k:0 for k in ["C","D","A","E","G","other"]}
        for _,r in g.iterrows():
            for w in str(r.top15_tfidf).split(","):
                w=w.strip(); total+=1
                m=match(w)
                if m:
                    matched+=1; matched_terms.add(w); depths.append(m[3])
                    cc=code(m[1]); cats[cc if cc in cats else "other"]+=1
        rows.append({"representation":rep,"method":method,"n_topics":len(g),
                     "evaluated_terms":total,"matched_occurrences":matched,
                     "unique_matched_terms":len(matched_terms),
                     "mapping_rate":round(matched/total,4) if total else None,
                     "mean_depth":round(float(np.mean(depths)),3) if depths else None,
                     "median_depth":float(np.median(depths)) if depths else None,
                     "min_depth":int(np.min(depths)) if depths else None,
                     "max_depth":int(np.max(depths)) if depths else None,
                     **{"cat_"+k:v for k,v in cats.items()}})
D=pd.DataFrame(rows)
D.to_csv(OUT/"mesh_grounding_all_methods.csv",index=False)
print(D.to_string(index=False))
