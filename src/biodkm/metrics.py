"""Frozen scoring conventions as explicit reusable functions."""

def binary_basis(documents):
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer=CountVectorizer(min_df=5,max_df=.95,binary=True,stop_words='english')
    return vectorizer.fit_transform(documents).tocsc(),vectorizer.vocabulary_

def npmi(words,binary,vocabulary,*,undefined='exclude',epsilon=1e-12):
    import numpy as np
    if undefined not in {'exclude','minus_one'}:raise ValueError('Explicit undefined-pair convention required')
    ids=[vocabulary[w] for w in words if w in vocabulary];n=binary.shape[0]
    if not n:raise ValueError('Empty reference corpus')
    frequencies=np.asarray(binary.sum(axis=0)).ravel();scores=[]
    for i,a in enumerate(ids):
        for b in ids[i+1:]:
            joint=float(binary[:,a].multiply(binary[:,b]).sum())/n
            if joint<epsilon:
                if undefined=='minus_one':scores.append(-1.)
                continue
            pa,pb=frequencies[a]/n,frequencies[b]/n
            scores.append(float(np.clip(np.log(joint/(pa*pb+epsilon))/-np.log(joint+epsilon),-1,1)))
    return float(np.mean(scores)) if scores else None

def coherence_means(scores,document_counts):
    import numpy as np
    s=np.asarray(scores,dtype=float);w=np.asarray(document_counts,dtype=float)
    if s.shape!=w.shape or np.any(w<0):raise ValueError('Invalid score/count arrays')
    keep=np.isfinite(s)&(w>0)
    if not keep.any():return {'unweighted':None,'document_weighted':None}
    return {'unweighted':float(s[keep].mean()),'document_weighted':float(np.average(s[keep],weights=w[keep]))}

def geometric_scores(coordinates,labels,*,exclude_noise=True):
    import numpy as np
    from sklearn.metrics import silhouette_score,davies_bouldin_score
    x=np.asarray(coordinates);y=np.asarray(labels)
    keep=y!=-1 if exclude_noise else np.ones(len(y),dtype=bool)
    x,y=x[keep],y[keep]
    return {'silhouette':float(silhouette_score(x,y)),'davies_bouldin':float(davies_bouldin_score(x,y)),
            'documents':len(y),'topics':len(set(y)-{-1})}

def alignment(reference,labels,*,population=None):
    import numpy as np
    from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,homogeneity_completeness_v_measure
    truth=np.asarray(reference);lab=np.asarray(labels)
    if truth.shape!=lab.shape:raise ValueError('Labels must align by PMID before scoring')
    if population is not None:truth,lab=truth[population],lab[population]
    if not len(lab):raise ValueError('Empty evaluation population')
    h,c,v=homogeneity_completeness_v_measure(truth,lab)
    purity=sum(np.unique(truth[lab==cl],return_counts=True)[1].max() for cl in set(lab)-{-1})/len(lab)
    return dict(ARI=adjusted_rand_score(truth,lab),NMI=normalized_mutual_info_score(truth,lab),homogeneity=h,completeness=c,V_measure=v,purity=float(purity))
