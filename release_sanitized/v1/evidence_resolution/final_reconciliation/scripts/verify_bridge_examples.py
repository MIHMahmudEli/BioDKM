"""Verify selected bridge topics against raw assignments, occupancy and keywords."""
import re, json
from pathlib import Path
import numpy as np, pandas as pd, nltk
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
QUERIES = ["diabetes mellitus","cancer neoplasm","cardiovascular disease","neurological disorders",
           "stroke cerebrovascular","hypertension blood pressure","Alzheimer disease dementia","Parkinson disease"]
raw = pd.read_csv(ROOT/"data/pubmed_dataset.csv")
cat = np.empty(len(raw), dtype=object)
pos = 0
for q in QUERIES:
    n = {"diabetes mellitus":1922,"cancer neoplasm":1951,"cardiovascular disease":1722,
         "neurological disorders":1586,"stroke cerebrovascular":1880,"hypertension blood pressure":1747,
         "Alzheimer disease dementia":1753,"Parkinson disease":1504}[q]
    cat[pos:pos+n]=q; pos+=n
try: STOP=set(nltk.corpus.stopwords.words("english"))
except LookupError: nltk.download("stopwords",quiet=True); STOP=set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t,str): return ""
    t=re.sub(r"[^a-zA-Z\s]"," ",t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w)>2)
keep=[i for i,t in enumerate(raw.Abstract) if clean(t)]
cat_by_pm=dict(zip(raw.PMID.values,cat))
SEL = [("tfidf",0),("tfidf",3),("biobert",64),("biobert",14),("minilm",32),("minilm",69),
       ("pubmedbert",2),("scibert",2)]
rows=[]
for tag,c in SEL:
    A=pd.read_csv(AV/tag/f"assignments_{tag}.csv")
    K=pd.read_csv(AV/tag/f"topic_keywords_{tag}.csv")
    lab=A.HDBSCAN_Cluster.values
    idx=np.where(lab==c)[0]
    assert len(idx)>0, (tag,c)
    cats=np.array([cat_by_pm[p] for p in A.PMID.values[idx]])
    frac=np.array([(cats==q).mean() for q in QUERIES])
    ent=float(-np.sum(frac*np.log(frac+1e-12)))
    kr=K[(K.method=="HDBSCAN")&(K.cluster==c)]
    kw=str(kr.top15_tfidf.iloc[0]) if len(kr) else ""
    npmi=float(kr.npmi.iloc[0]) if len(kr) else None
    saved=pd.read_csv(OUT/"bridge_topics_verified.csv")
    sr=saved[(saved.representation==tag)&(saved.cluster==c)]
    rows.append({"representation":tag,"cluster":c,"n_docs_verified":len(idx),
                 "entropy_verified":round(ent,4),"entropy_saved":round(float(sr.category_entropy.iloc[0]),4) if len(sr) else None,
                 "n_strong_verified":int((frac>=0.10).sum()),"n_strong_saved":int(sr.n_strong_categories.iloc[0]) if len(sr) else None,
                 "npmi":round(npmi,4) if npmi is not None else None,"top15_exact":kw})
D=pd.DataFrame(rows)
D.to_csv(OUT/"bridge_examples_verified.csv",index=False)
print(D[["representation","cluster","n_docs_verified","entropy_verified","entropy_saved","n_strong_verified","n_strong_saved","npmi"]].to_string(index=False))
print("BRIDGE_VERIFIED", len(D))
