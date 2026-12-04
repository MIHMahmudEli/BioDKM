"""Shared maintained styles; frozen generators retain their original exact bytes."""
from contextlib import contextmanager

ALGORITHM_COLORS={'KMeans':'#0072B2','HDBSCAN':'#D55E00','Hierarchical':'#009E73'}
ALGORITHM_MARKERS={'KMeans':'o','HDBSCAN':'D','Hierarchical':'^'}
POSITIVE_EDGE='#0072B2'
NEGATIVE_EDGE='#D55E00'
EDGE_WIDTH_PER_R=6.

@contextmanager
def publication_style():
    import matplotlib as mpl
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7}):yield

def edge_style(r):
    if not -1<=r<=1:raise ValueError('Finite Pearson correlation in [-1,1] required')
    return {'width':EDGE_WIDTH_PER_R*abs(r),'color':POSITIVE_EDGE if r>=0 else NEGATIVE_EDGE,'style':'solid' if r>=0 else 'dashed'}
