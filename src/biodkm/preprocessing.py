"""Explicit cleaning variants; stop words supplied or loaded locally on request."""
import re

def english_stopwords():
    import os
    explicit=os.environ.get('BIODKM_NLTK_DATA')
    if explicit:
        from pathlib import Path
        return frozenset((Path(explicit)/'corpora/stopwords/english').read_text(encoding='utf-8').splitlines())
    from nltk.corpus import stopwords
    # Deliberately no automatic network download.
    return frozenset(stopwords.words('english'))

def clean_text(text,stop_words,mode='space'):
    if mode not in {'space','delete'}:raise ValueError('mode must be space or delete')
    if not isinstance(text,str):return ''
    text=re.sub(r'[^a-zA-Z\s]',' ' if mode=='space' else '',text.lower())
    return ' '.join(w for w in text.split() if w not in stop_words and len(w)>2)

def cleaned_corpus(frame,stop_words,mode='space'):
    values=frame.Abstract.map(lambda t:clean_text(t,stop_words,mode))
    return values[values.ne('')].set_axis(frame.loc[values.ne(''),'PMID'])
