"""Uniform-convention (authoritative skip) NPMI for ablation configurations.

Recomputed from genuine saved embeddings + PMID-keyed assignments, except the
noise ablation which uses its saved per-topic scores. No GPU rerun.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
V2 = ROOT / "evidence_resolution/reruns/kaggle_outputs_v2"
DV = ROOT / "evidence_resolution/dependent_v1"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
try: STOP=set(nltk.corpus.stopwords.words("english"))
except LookupError: nltk.download("stopwords",quiet=True); STOP=set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t,str): return ""
    t=re.sub(r"[^a-zA-Z\s]"," ",t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w)>2)
raw=pd.read_csv(ROOT/"data/pubmed_dataset.csv")
docs=[d for d in (clean(t) for t in raw.Abstract) if d]
assert len(docs)==14064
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

rows=[]
def add(tag, family, lab, src, n_docs_total=14064):
    mask=lab!=-1
    sizes=pd.Series(lab[mask]).value_counts()
    vals=[]
    for c in sizes.index:
        sub=[docs[i] for i in np.where(mask&(lab==c))[0]]
        if len(sub)<2: continue
        tv=TfidfVectorizer(max_features=200,min_df=1,stop_words="english")
        m=tv.fit_transform(sub); sc=np.asarray(m.mean(axis=0)).flatten()
        names=tv.get_feature_names_out()
        words=[names[i] for i in np.argsort(-sc)[:15]]
        v=npmi(words[:10])
        if v is not None: vals.append((int((lab==c).sum()),v))
    if not vals: return
    n=np.array([x[0] for x in vals],float); s=np.array([x[1] for x in vals],float)
    rows.append({"configuration":tag,"family":family,"n_topics":int(len(sizes)),
                 "core_docs":int(mask.sum()),"coverage_pct":round(100*mask.mean(),2),
                 "unweighted_npmi":round(float(s.mean()),4),"document_weighted_npmi":round(float(np.average(s,weights=n)),4),
                 "n_scored_topics":len(vals),"npmi_convention":"authoritative_skip","source":src})

# one-factor v2 grid configurations with verified embeddings + assignments
for tag in ["cleaned256","cleaned512","mcs15","mcs20","mcs50","mcs75","mcs100","ms2","ms10","seed101","seed202"]:
    d=V2/tag
    if not (d/"assignments.csv").exists(): continue
    A=pd.read_csv(d/"assignments.csv")
    fam = "input_window" if tag.startswith("cleaned") else (
          "min_cluster_size" if tag.startswith("mcs") else (
          "min_samples" if tag.startswith("ms") else "umap_seed"))
    add(tag,fam,A.Cluster.values,str(d))
# repaired dimensionality runs
for dim in [5,10,20,50]:
    A=pd.read_csv(DV/f"kaggle_outputs/dim{dim}/assignments_dim{dim}.csv")
    add(f"dim{dim}","umap_dimension",A.Cluster.values,str(DV/f"kaggle_outputs/dim{dim}"))

D=pd.DataFrame(rows)
D.to_csv(OUT/"ablation_uniform_npmi.csv",index=False)
print(D.to_string(index=False))

# noise ablation weighted NPMI from saved per-topic scores
P=pd.read_csv(DV/"metrics/noise_ablation_authoritative_per_topic.csv")
nrows=[]
for (scope,cfg),g in P.groupby(["scope","config"]):
    g=g[g.npmi.notna()]
    nrows.append({"scope":scope,"config":cfg,"n_topics":len(g),"n_docs":int(g.n_docs.sum()),
                  "unweighted_npmi":round(float(g.npmi.mean()),4),
                  "document_weighted_npmi":round(float(np.average(g.npmi,weights=g.n_docs)),4)})
N=pd.DataFrame(nrows)
N.to_csv(OUT/"noise_ablation_weighted_npmi.csv",index=False)
print("\nNOISE"); print(N.to_string(index=False))
print("ABLATION_NPMI_DONE")
