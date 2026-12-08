"""Explicit representation operations; no models are loaded at import time."""

def sparse_features(documents,*,max_features=5000,min_df=5,max_df=.9):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    vectorizer=TfidfVectorizer(max_features=max_features,min_df=min_df,max_df=max_df,stop_words='english')
    return normalize(vectorizer.fit_transform(documents),norm='l2'),vectorizer

def masked_mean(hidden_states,attention_mask):
    """NumPy equivalent of the recorded attention-masked mean; includes special tokens."""
    import numpy as np
    hidden=np.asarray(hidden_states);mask=np.asarray(attention_mask,dtype=hidden.dtype)[...,None]
    if hidden.ndim!=3 or mask.shape[:2]!=hidden.shape[:2]:raise ValueError('Hidden-state/mask dimensions differ')
    return (hidden*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1e-9)

def contextual_features(documents,tokenizer,model,*,max_length=128,batch_size=32):
    """Explicit execution with caller-provided pinned model/device; never download.

    This maintained path has not been validated by new encoder inference in Step10D.
    """
    import numpy as np
    import torch
    from sklearn.preprocessing import normalize
    if max_length<1 or batch_size<1:raise ValueError('Positive window and batch size required')
    model.eval();batches=[]
    with torch.no_grad():
        for i in range(0,len(documents),batch_size):
            encoded=tokenizer(documents[i:i+batch_size],padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(model.device)
            hidden=model(**encoded).last_hidden_state
            mask=encoded['attention_mask'].unsqueeze(-1).expand(hidden.size()).float()
            batches.append(((hidden*mask).sum(1)/mask.sum(1).clamp(min=1e-9)).cpu().numpy())
    if not batches:raise ValueError('No documents')
    return normalize(np.vstack(batches),norm='l2')
