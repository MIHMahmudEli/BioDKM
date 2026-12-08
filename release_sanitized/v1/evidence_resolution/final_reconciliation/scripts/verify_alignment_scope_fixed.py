from pathlib import Path
import pandas as pd
ROOT=Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV=ROOT/"evidence_resolution/authoritative_v1/kaggle_outputs"
AL=pd.read_csv(ROOT/"evidence_resolution/dependent_v1/metrics/external_alignment_authoritative.csv")
ok=True
for _,r in AL.iterrows():
    A=pd.read_csv(AV/r.representation/f"assignments_{r.representation}.csv")
    core=int((A.HDBSCAN_Cluster.values!=-1).sum())
    exp=core if r.scope=="core_subset" else len(A)
    if int(r.n_docs)!=exp: ok=False; print("MISMATCH",r.representation,r.method,r.scope,r.n_docs,exp)
print("ALIGNMENT_SCOPES_OK",ok,"rows",len(AL),"core_subset uses HDBSCAN core for all methods")
