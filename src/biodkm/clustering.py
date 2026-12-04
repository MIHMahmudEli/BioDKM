"""Explicit optional fits and deterministic all-document centroid repartition."""

def project(features,*,dimensions=2,neighbors=15,min_dist=.1,metric='cosine',seed=42):
    import umap
    return umap.UMAP(n_components=dimensions,n_neighbors=neighbors,min_dist=min_dist,metric=metric,random_state=seed).fit_transform(features)

def fit_partition(coordinates,method,*,k=5,seed=42,n_init=20,min_cluster_size=30,min_samples=5):
    if method=='KMeans':
        from sklearn.cluster import KMeans
        model=KMeans(n_clusters=k,random_state=seed,n_init=n_init)
    elif method in {'Ward','Hierarchical'}:
        from sklearn.cluster import AgglomerativeClustering
        model=AgglomerativeClustering(n_clusters=k,linkage='ward')
    elif method=='HDBSCAN':
        import hdbscan
        model=hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,min_samples=min_samples,metric='euclidean')
    else:raise ValueError('Unknown clustering method')
    return model.fit_predict(coordinates)

def centroid_repartition(coordinates,labels):
    """Hard nearest original non-noise centroid for ALL documents, including core."""
    import numpy as np
    from sklearn.metrics import pairwise_distances_argmin
    x=np.asarray(coordinates);labels=np.asarray(labels)
    if len(x)!=len(labels):raise ValueError('Coordinates and labels must align')
    clusters=np.unique(labels[labels!=-1])
    if not len(clusters):raise ValueError('No original non-noise centroids')
    centroids=np.vstack([x[labels==c].mean(axis=0) for c in clusters])
    return clusters[pairwise_distances_argmin(x,centroids)]
