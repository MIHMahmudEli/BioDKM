"""Local descriptor extraction; never substitute it for frozen primary terms."""

def extract_keywords(documents,labels,*,max_features=200,top_n=15):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    labels=np.asarray(labels)
    if len(documents)!=len(labels):raise ValueError('Documents and labels must align')
    rows=[]
    for cluster in sorted(set(labels)-{-1}):
        selected=[documents[i] for i in np.flatnonzero(labels==cluster)]
        if len(selected)<2:continue
        vectorizer=TfidfVectorizer(max_features=max_features,min_df=1,stop_words='english')
        matrix=vectorizer.fit_transform(selected)
        weights=np.asarray(matrix.mean(axis=0)).ravel();names=vectorizer.get_feature_names_out()
        rows.append({'cluster':int(cluster),'n_docs':len(selected),'keywords':names[np.argsort(-weights)[:top_n]].tolist()})
    return rows
