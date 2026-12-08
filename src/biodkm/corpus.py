"""Load the frozen corpus; acquisition notebooks remain archived producers."""
from pathlib import Path
from .artifacts import sha256

CORPUS_SHA256='6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627'

def load_corpus(path,expected_sha256=CORPUS_SHA256):
    import pandas as pd
    path=Path(path)
    if expected_sha256 and sha256(path)!=expected_sha256:raise ValueError('Corpus hash does not match the specified version')
    data=pd.read_csv(path)
    if list(data.columns)!=['PMID','Title','Abstract'] or not data.PMID.is_unique:raise ValueError('Invalid corpus schema or duplicate PMID')
    return data

def retrieval_categories(pmids,query_blocks):
    """Reconstruct single query provenance by saved block order, not clinical labels."""
    import pandas as pd
    categories=[name for name,count in query_blocks for _ in range(count)]
    if len(categories)!=len(pmids) or len(set(pmids))!=len(pmids):raise ValueError('Block count/PMID mismatch')
    return pd.Series(categories,index=list(pmids),name='retrieval_category')
