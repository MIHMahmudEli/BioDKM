"""Aggregate genuine scalability measurements and compute NPMI from saved labels."""
import re
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.feature_extraction.text import CountVectorizer
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
BASE = ROOT/"evidence_resolution/final_reconciliation/scalability_v2"
OUT = BASE/"outputs"
MET = ROOT/"evidence_resolution/final_reconciliation/metrics"
try: STOP=set(nltk.corpus.stopwords.words("english"))
except LookupError: nltk.download("stopwords",quiet=True); STOP=set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t,str): return ""
    t=re.sub(r"[^a-zA-Z\s]"," ",t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w)>2)
raw=pd.read_csv(ROOT/"data/pubmed_dataset.csv")
docs=[d for d in (clean(t) for t in raw.Abstract) if d]
bv=CountVectorizer(min_df=5,max_df=0.95,binary=True,stop_words="english")
B=bv.fit_transform(docs); vocab,wf,ND=bv.vocabulary_,np.asarray(B.sum(axis=0)).flatten(),B.shape[0]
def npmi(words):
    ids=[vocab[w] for w in words if w in vocab]
    if len(ids)<2: return None
    vals=[]
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            a,b=ids[i],ids[j]; pi,pj=wf[a]/ND,wf[b]/ND
            pij=float(B[:,a].multiply(B[:,b]).sum())/ND
            if pij<1e-12: continue
            vals.append(float(np.clip(np.log(pij/(pi*pj+1e-12))/(-np.log(pij+1e-12)),-1,1)))
    return float(np.mean(vals)) if vals else None
# NPMI needs top keywords per topic; recompute from docs and labels using mean TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
def mean_npmi(idx,lab):
    mask=lab!=-1; vals=[]
    for c in set(lab[mask]):
        sub=[docs[idx[i]] for i in np.where(mask&(lab==c))[0]]
        if len(sub)<2: continue
        tv=TfidfVectorizer(max_features=200,min_df=1,stop_words="english")
        m=tv.fit_transform(sub); sc=np.asarray(m.mean(axis=0)).flatten()
        names=tv.get_feature_names_out()
        words=[names[i] for i in np.argsort(-sc)[:10]]
        v=npmi(words)
        if v is not None: vals.append(v)
    return float(np.mean(vals)) if vals else None

rows=[]
for tag in ["tfidf","biobert","pubmedbert","scibert","minilm"]:
    d=OUT/tag
    if not (d/"result.csv").exists(): continue
    R=pd.read_csv(d/"result.csv")
    for _,r in R.iterrows():
        idx=np.sort(np.random.RandomState(42).choice(14064,int(r.N),replace=False))
        a=pd.read_csv(d/f"assign_{tag}_{int(r.N)}_{int(r["repeat"])}.csv")
        m=mean_npmi(idx,a.HDBSCAN.values)
        row=r.to_dict(); row["mean_npmi"]=round(m,4) if m is not None else None
        rows.append(row)
D=pd.DataFrame(rows)
D.to_csv(MET/"scalability_v2_individual.csv",index=False)
G=D.groupby(["representation","N"]).agg(
    feat_mean=("feature_seconds","mean"),feat_sd=("feature_seconds","std"),
    umap_mean=("umap_seconds","mean"),umap_sd=("umap_seconds","std"),
    hdb_mean=("hdbscan_seconds","mean"),hdb_sd=("hdbscan_seconds","std"),
    total_mean=("total_seconds","mean"),total_sd=("total_seconds","std"),
    throughput_mean=("throughput_docs_per_s","mean"),throughput_sd=("throughput_docs_per_s","std"),
    gpu_mb_mean=("peak_gpu_mb","mean"),topics_mean=("n_topics","mean"),
    coverage_mean=("coverage_pct","mean"),npmi_mean=("mean_npmi","mean")).round(3).reset_index()
G.to_csv(MET/"scalability_v2_summary.csv",index=False)
print("SCALABILITY_TABLES_DONE",len(D),len(G))
