"""Verify bootstrap, Mann-Whitney/Holm, effect sizes, sentinel recovery and entropy."""
import json, itertools, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, shapiro
ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
DM = ROOT / "evidence_resolution/dependent_v1/metrics"
MET = ROOT / "evidence_resolution/final_reconciliation/metrics"
TAGS = ["tfidf","biobert","pubmedbert","scibert","minilm"]

# per-topic scores from authoritative keywords
scores={}
for t in TAGS:
    K=pd.read_csv(AV/t/f"topic_keywords_{t}.csv")
    scores[t]=K[K.method=="HDBSCAN"].npmi.dropna().values.astype(float)

EF=pd.read_csv(DM/"effect_sizes_multiplicity_adjusted.csv")
rows=[]
for _,r in EF.iterrows():
    a,b=scores[r.rep_a],scores[r.rep_b]
    u,p=mannwhitneyu(a,b,alternative="two-sided")
    pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    d=(a.mean()-b.mean())/pooled
    rows.append({"pair":f"{r.rep_a}-{r.rep_b}","n_a_saved":int(r.n_a),"n_a_true":len(a),
                 "n_b_saved":int(r.n_b),"n_b_true":len(b),"U_saved":float(r.U),"U_recomputed":float(u),
                 "p_saved":float(r.p_raw),"p_recomputed":float(p),"d_saved":float(r.cohens_d),"d_recomputed":round(float(d),4)})
V=pd.DataFrame(rows)
V.to_csv(MET/"statistical_verification.csv",index=False)
print("MW U match",bool(np.allclose(V.U_saved,V.U_recomputed,atol=0.01)),
      "p match",bool(np.allclose(V.p_saved,V.p_recomputed,atol=1e-6)),
      "d match",bool(np.allclose(V.d_saved,V.d_recomputed,atol=1e-4)),
      "n match",bool((V.n_a_saved==V.n_a_true).all() and (V.n_b_saved==V.n_b_true).all()))
# Holm recomputation
pairs=EF.p_raw.values; order=np.argsort(pairs); m=len(pairs); prev=0
holm=np.empty(m)
for rank,i in enumerate(order):
    prev=max(prev,min(1,(m-rank)*pairs[i])); holm[i]=prev
print("Holm match",bool(np.allclose(holm,EF.p_holm.values,atol=1e-9)),
      "significant",int((holm<0.05).sum()))
# Shapiro on per-topic scores
sh=[]
for t in TAGS:
    W,p=shapiro(scores[t]); sh.append({"representation":t,"n":len(scores[t]),"W":round(float(W),4),"p":round(float(p),4)})
pd.DataFrame(sh).to_csv(MET/"shapiro_current_scores.csv",index=False)
print(pd.DataFrame(sh).to_string(index=False))
# Bootstrap CI bounds
B=pd.read_csv(DM/"bootstrap_intervals_dependent.csv")
print("CI bounds ok",bool(((B.ci_low<=B.estimate)&(B.estimate<=B.ci_high)).all()))
# Sentinel verification
sn=pd.read_csv(DM/"sentinel_topic_replication.csv")
sets={}
for t in TAGS:
    K=pd.read_csv(AV/t/f"topic_keywords_{t}.csv")
    sub=K[K.method=="HDBSCAN"].sort_values("npmi",ascending=False).head(10)
    sets[t]=[set(str(w).strip() for w in str(x).split(",")) for x in sub.top15_tfidf]
ok=True; rec=[]
for _,r in sn.iterrows():
    ws=sets[r.representation][int(r.sentinel_rank)-1]
    best=max((len(ws&ow)/len(ws|ow) for o,ls in sets.items() if o!=r.representation for ow in ls),default=0)
    rec.append(round(best,4))
    if abs(best-r.max_keyword_jaccard)>0.0002: ok=False
print("sentinel rows",len(sn),"denominator check", {t:len(sets[t]) for t in TAGS},
      "threshold",int(sn["replicated_jaccard_ge_0.3"].sum()),"/",len(sn),"jaccard match",ok)
# Entropy raw vs normalized for verified bridges
BR=pd.read_csv(MET/"bridge_examples_verified.csv")
BR["normalized_entropy"]=BR.entropy_verified/np.log(8)
BR.to_csv(MET/"bridge_entropy_normalized.csv",index=False)
print(BR[["representation","cluster","entropy_verified","normalized_entropy"]].to_string(index=False))
print("VERIFICATION_DONE")
