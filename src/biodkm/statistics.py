"""Descriptive/internal comparisons; dependence is not repaired by these functions."""

def jaccard(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b) if a|b else 0.

def holm_adjust(pvalues):
    import numpy as np
    p=np.asarray(pvalues,dtype=float)
    if p.ndim!=1 or np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):raise ValueError('Invalid p-values')
    order=np.argsort(p);adjusted=np.empty(len(p));previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1.,(len(p)-rank)*p[index]));adjusted[index]=previous
    return adjusted

def signed_cohen_d(a,b):
    import numpy as np
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if min(len(a),len(b))<2:raise ValueError('At least two observations per group required')
    pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return float((a.mean()-b.mean())/pooled) if pooled else float('nan')

def topic_bootstrap(scores,rng,*,draws=1000):
    """Caller supplies RNG to preserve interleaving across representations/procedures."""
    import numpy as np
    a=np.asarray(scores,dtype=float)
    if not len(a):raise ValueError('No topics')
    return np.array([rng.choice(a,size=len(a),replace=True).mean() for _ in range(draws)])

def partition_agreement(a,b):
    from sklearn.metrics import adjusted_rand_score,adjusted_mutual_info_score
    if not a.index.is_unique or not b.index.is_unique:raise ValueError('Duplicate PMID')
    if set(a.index)!=set(b.index):raise ValueError('Explicit common population required')
    b=b.reindex(a.index)
    return {'ARI':adjusted_rand_score(a,b),'AMI':adjusted_mutual_info_score(a,b)}
