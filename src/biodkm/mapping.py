"""Literal dictionary mapping and topic-level retrieval affinities, not clinical inference."""
import ast
from pathlib import Path

def load_frozen_dictionary(path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MESH_DATABASE' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('No literal MESH_DATABASE found; producer was not executed')

def lexical_match(word,dictionary):
    word=word.lower().strip()
    if word in dictionary:return word,dictionary[word],'exact'
    for term,value in dictionary.items():
        if term in word or word in term:return term,value,'substring'
    return None,None,'unmatched'

def occupancy(labels,categories,category_order):
    import pandas as pd
    if not labels.index.is_unique or not categories.index.is_unique:raise ValueError('PMIDs must be unique')
    selected=categories.reindex(labels.index)
    if selected.isna().any() or not set(selected).issubset(category_order):raise ValueError('Missing or unknown category provenance')
    mask=labels.ne(-1)
    counts=pd.crosstab(labels[mask],selected[mask]).reindex(columns=category_order,fill_value=0).sort_index()
    return counts.div(counts.sum(axis=1),axis=0)

def signed_edges(occupancies):
    """All undirected pairs; constant-vector coefficients remain NaN, not zero."""
    correlation=occupancies.corr(method='pearson');edges=[]
    for i,a in enumerate(correlation.columns):
        for b in correlation.columns[i+1:]:edges.append({'source':a,'target':b,'r':float(correlation.loc[a,b]),'n_topics':len(occupancies)})
    return edges

def bridge_topics(occupancies,*,minimum_share=.1,minimum_categories=3):
    import numpy as np
    out=occupancies.copy();p=out.to_numpy()
    entropy=-np.sum(np.where(p>0,p*np.log(np.where(p>0,p,1)),0),axis=1)
    out['entropy']=entropy;out['strong_categories']=(p>=minimum_share).sum(axis=1)
    return out[out.strong_categories>=minimum_categories]
