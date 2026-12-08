"""Targeted evidence checks for Section 4.3: contamination, weighted NPMI,
native LDA coherence and bridge-topic verification. All local, no GPU."""
import ast, json, re
from pathlib import Path
import numpy as np, pandas as pd, nltk
from sklearn.feature_extraction.text import CountVectorizer
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
DV = ROOT / "evidence_resolution/dependent_v1"
OUT = ROOT / "evidence_resolution/final_reconciliation/metrics"
OUT.mkdir(parents=True, exist_ok=True)
try:
    STOP = set(nltk.corpus.stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(nltk.corpus.stopwords.words("english"))
def clean(t):
    if not isinstance(t, str): return ""
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 2)
raw = pd.read_csv(ROOT / "data/pubmed_dataset.csv")
docs = [d for d in (clean(t) for t in raw.Abstract) if d]
assert len(docs) == 14064
DOCSET = [set(d.split()) for d in docs]

# --- 1. XML/MathML contamination audit ---
MARKUP = {"mrow","annotation","semantics","mathml","xmlns","msup","msub","mfrac","msqrt",
          "mtext","mtable","mtr","mtd","mo","mi","mn","xref","href","www","http","org","sup","sub","inf"}
doc_hit = np.array([bool(ds & MARKUP) for ds in DOCSET])
cnt = pd.Series([w for ds in DOCSET for w in (ds & MARKUP)]).value_counts()
print("CONTAMINATION docs", int(doc_hit.sum()), "pct", round(100*doc_hit.mean(),2))
print(cnt.to_string())

# topic-level contamination: fraction of top-15 keywords that are markup tokens
rows = []
for tag in ["tfidf","biobert","pubmedbert","scibert","minilm"]:
    K = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
    K["tag"] = tag
    words = K.top15_tfidf.fillna("").apply(lambda s: [w.strip() for w in str(s).split(",")])
    K["markup_terms"] = words.apply(lambda ws: [w for w in ws if w in MARKUP])
    K["markup_count"] = K.markup_terms.apply(len)
    K["artifact_dominated"] = K.markup_count >= 3
    rows.append(K[["tag","method","cluster","n_docs","npmi","markup_terms","markup_count","artifact_dominated"]])
CT = pd.concat(rows, ignore_index=True)
CT.to_csv(OUT / "contamination_topics.csv", index=False)
print("\nARTIFACT_DOMINATED_TOPICS", int(CT.artifact_dominated.sum()), "of", len(CT))
print(CT[CT.artifact_dominated].to_string(index=False))

# influence on aggregate NPMI: unweighted and document-weighted, with/without artifact topics
agg = []
for tag in ["tfidf","biobert","pubmedbert","scibert","minilm"]:
    K = pd.read_csv(AV / tag / f"topic_keywords_{tag}.csv")
    s = CT[(CT.tag==tag)].set_index(["method","cluster"])
    K = K.join(s[["markup_count","artifact_dominated"]], on=["method","cluster"])
    for method, g in K.groupby("method"):
        g = g[g.npmi.notna()]
        unweighted = float(g.npmi.mean())
        weighted = float(np.average(g.npmi, weights=g.n_docs))
        keep = g[~g.artifact_dominated]
        uw_excl = float(keep.npmi.mean()) if len(keep) else None
        w_excl = float(np.average(keep.npmi, weights=keep.n_docs)) if len(keep) else None
        agg.append({"tag":tag,"method":method,"n_topics":len(g),"n_docs":int(g.n_docs.sum()),
                    "unweighted_npmi":round(unweighted,4),"document_weighted_npmi":round(weighted,4),
                    "unweighted_excl_artifacts":round(uw_excl,4) if uw_excl is not None else None,
                    "weighted_excl_artifacts":round(w_excl,4) if w_excl is not None else None,
                    "artifact_topics":int(g.artifact_dominated.sum()),
                    "artifact_docs":int(g[g.artifact_dominated].n_docs.sum())})
A = pd.DataFrame(agg)
A.to_csv(OUT / "weighted_npmi_and_contamination_sensitivity.csv", index=False)
print("\nAGGREGATE"); print(A.to_string(index=False))

# --- 2. native LDA topic coherence under shared convention ---
src = (ROOT/"kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py").read_text(encoding="utf-8")
tree = ast.parse(src)
# reuse NPMI definition from authoritative worker by reimplementing identically
bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]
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
lda_topics = pd.read_csv(DV/"comparator_outputs/lda/lda_topic_keywords.csv")
scores=[]
for _,r in lda_topics.iterrows():
    words=[w.strip() for w in str(r.top15_lda).split(",")][:10]
    scores.append({"topic":int(r.topic),"npmi":npmi(words)})
L = pd.DataFrame(scores)
L.to_csv(OUT/"native_lda_topic_coherence.csv", index=False)
print("\nNATIVE_LDA", len(L), "mean", round(float(L.npmi.mean()),4), "median", round(float(L.npmi.median()),4),
      "min", round(float(L.npmi.min()),4), "max", round(float(L.npmi.max()),4), "undefined", int(L.npmi.isna().sum()))

# --- 3. bridge-topic verification ---
BR = pd.read_csv(DV/"metrics/bridge_topics_authoritative.csv").merge(CT[["tag","method","cluster","artifact_dominated","markup_count"]],
      left_on=["representation","cluster"], right_on=["tag","cluster"], how="left")
BR = BR[BR.method=="HDBSCAN"].copy()
BR["artifact_dominated"] = BR.artifact_dominated.fillna(False)
BR.to_csv(OUT/"bridge_topics_verified.csv", index=False)
print("\nBRIDGE", len(BR), "artifact-dominated", int(BR.artifact_dominated.sum()))
print(BR.groupby("representation").agg(n=("cluster","size"), artifacts=("artifact_dominated","sum"),
      entropy_median=("category_entropy","median")).to_string())
print("KNOWLEDGE_CHECKS_DONE")
