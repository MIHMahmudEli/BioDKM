"""Genuine BERTopic evaluation reusing the verified authoritative BioBERT embeddings.

Run with the isolated .venv_bertopic interpreter. Output is a local cross-check of
the Kaggle BERTopic kernel; both are retained.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd, nltk, umap, hdbscan
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import trustworthiness
from bertopic import BERTopic

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
D = ROOT / "evidence_resolution/dependent_v1"
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs/biobert"
OUT = D / "comparator_outputs/bertopic_local"; OUT.mkdir(parents=True, exist_ok=True)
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
keep = [i for i, t in enumerate(raw.Abstract) if clean(t)]
docs = [clean(raw.Abstract.iloc[i]) for i in keep]
pmids = raw.PMID.values[keep]
X = np.load(AV / "features_biobert.npy")
A = pd.read_csv(AV / "assignments_biobert.csv")
assert np.array_equal(A.PMID.values, pmids) and X.shape == (14064, 768)

umap_model = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
hdb_model = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5, metric="euclidean")
vec_model = CountVectorizer(stop_words="english", min_df=5, max_df=0.95, lowercase=True)
tm = BERTopic(embedding_model=None, umap_model=umap_model, hdbscan_model=hdb_model,
              vectorizer_model=vec_model, nr_topics=None, verbose=False, calculate_probabilities=False)
topics, _ = tm.fit_transform(docs, X)
E = np.asarray(umap_model.transform(X)); lab = np.asarray(topics)
mask = lab != -1
sizes = pd.Series(lab[mask]).value_counts()
sil = round(float(silhouette_score(E[mask], lab[mask])), 4) if len(sizes) > 1 else None
db = round(float(davies_bouldin_score(E[mask], lab[mask])), 4) if len(sizes) > 1 else None

bv = CountVectorizer(min_df=5, max_df=0.95, binary=True, stop_words="english")
B = bv.fit_transform(docs)
vocab, wf, ND = bv.vocabulary_, np.asarray(B.sum(axis=0)).flatten(), B.shape[0]
def npmi(words):
    ids = [vocab[w] for w in words if w in vocab]
    if len(ids) < 2: return None
    vals=[]
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            a,b=ids[i],ids[j]; pi,pj=wf[a]/ND,wf[b]/ND
            pij=float(B[:,a].multiply(B[:,b]).sum())/ND
            if pij<1e-12: continue
            vals.append(float(np.clip(np.log(pij/(pi*pj+1e-12))/(-np.log(pij+1e-12)),-1,1)))
    return float(np.mean(vals)) if vals else None
kw=[]
for c in sorted(set(lab[mask])):
    words=[w for w,_ in (tm.get_topic(int(c)) or [])[:15]]
    kw.append({"cluster":int(c),"n_docs":int((lab==c).sum()),"top15_cTFIDF":", ".join(words),"npmi":npmi(words[:10])})
scores=[r["npmi"] for r in kw if r["npmi"] is not None]
T=float(trustworthiness(X[:4000],E[:4000],n_neighbors=15,metric="cosine"))
m={"representation":"BERTopic(local cross-check)","method":"BERTopic(c-TF-IDF)","n_topics":int(len(sizes)),
   "core_docs":int(mask.sum()),"noise_pct":round(100*float((~mask).mean()),2),
   "silhouette":sil,"davies_bouldin":db,"trustworthiness":round(T,4),
   "mean_npmi":round(float(np.mean(scores)),4) if scores else None}
pd.DataFrame(E,columns=["UMAP1","UMAP2"]).to_csv(OUT/"umap_bertopic.csv",index=False)
pd.DataFrame({"PMID":pmids,"Topic":lab}).to_csv(OUT/"assignments_bertopic.csv",index=False)
pd.DataFrame(kw).to_csv(OUT/"topic_keywords_bertopic.csv",index=False)
pd.DataFrame([m]).to_csv(OUT/"metrics_bertopic.csv",index=False)
json.dump({"source_embeddings":"authoritative_v1/kaggle_outputs/biobert/features_biobert.npy",
           "reused":True,"bertopic":"0.17.3","umap":umap.__version__,
           "hdbscan":__import__("importlib.metadata",fromlist=["version"]).version("hdbscan")},
          open(OUT/"config_bertopic.json","w"),indent=2)
print("BERTOPIC_LOCAL_DONE",m)
