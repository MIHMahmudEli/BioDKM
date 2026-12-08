"""High-resolution raster UMAP panels for Figure 4 (presentation-level re-rendering only).

Reproduces the design of the frozen producer
``evidence_resolution/final_reconciliation/figures/generate_figure04.py`` from the saved,
hash-verified UMAP coordinates and cluster assignments. Nothing is fitted, refitted,
subsampled or reassigned: every one of the 14,064 documents, including HDBSCAN noise,
is drawn in the original order with the original colours, marker size, axis limits and
panel geometry. Only the output format changes (lossless PNG instead of vector PDF).

Importing this module performs no I/O; matplotlib/numpy/pandas load inside functions.
"""
import io
from pathlib import Path

TAGS = ('tfidf', 'biobert', 'pubmedbert', 'scibert', 'minilm')
METHODS = (('kmeans', 'KMeans'), ('hdbscan', 'HDBSCAN'), ('ward', 'Hierarchical'))
LETTERS = 'abcdefghijklmno'
NOISE = '#c7c7c7'
BASE_PALETTE = ('#0072b2', '#e69f00', '#009e73', '#cc79a7', '#aa4422')
FIGSIZE_IN = (2.18, 1.48)                 # approved frozen panel geometry
AXES_RECT = (0.14, 0.15, 0.84, 0.83)
DISPLAY_WIDTH_IN = 0.30 * 492.66 / 72     # \includegraphics[width=.30\textwidth]; textwidth 492.66 pt
TARGET_PPI = 600
DEFAULT_DPI = 566                         # 2.18 in x 566 dpi = 1233 px = 600.7 ppi at displayed width
AUTH = 'evidence_resolution/authoritative_v1'
MAPPINGS = 'evidence_resolution/final_reconciliation/metrics/figure04_pmid_umap_{tag}.csv'


def panel_filename(row, col):
    tag, (key, _) = TAGS[row], METHODS[col]
    return f'fig04{LETTERS[3 * row + col]}_{tag}_{key}_umap.png'


def historical_filename(row, col):
    return f'fig04_{TAGS[row]}_{METHODS[col][0]}.pdf'


def _manifest(root):
    import csv
    with (root / AUTH / 'config/hash_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        return {r['path'].replace('\\', '/'): r['sha256'] for r in csv.DictReader(f)}


def _verified(root, manifest, rel):
    from .artifacts import sha256
    path = root / rel
    if sha256(path) != manifest[rel]:
        raise ValueError(f'Hash mismatch for frozen input {rel}')
    return path


def panel_data(root, stop_words=None):
    """Load and verify every panel input; return {tag: (frame, limits)}.

    Checks: manifest hashes; PMID order of assignments equals the frozen producer's
    PMID-keyed coordinate export; coordinates are identical to the saved UMAP array;
    per-method topic/core/noise/maximum-size counts equal the saved metrics. When a
    stop-word set is supplied, the cleaned-corpus PMID sequence is recomputed as well.
    """
    import numpy as np
    import pandas as pd
    from .config import repository_root
    root = repository_root(root)
    manifest = _manifest(root)
    pmids = None
    if stop_words is not None:
        from .preprocessing import clean_text
        raw = pd.read_csv(_verified(root, manifest, f'{AUTH}/kaggle_outputs/tfidf/pubmed_dataset.csv'))
        keep = raw.Abstract.map(lambda t: clean_text(t, stop_words) != '')
        pmids = pd.Index(raw.loc[keep, 'PMID'])
        if not (raw.PMID.is_unique and pmids.is_unique and len(pmids) == 14064):
            raise ValueError('Cleaned corpus does not reproduce the 14,064 analysed PMIDs')
    out = {}
    for tag in TAGS:
        folder = f'{AUTH}/kaggle_outputs/{tag}'
        coords = pd.read_csv(_verified(root, manifest, f'{folder}/umap_{tag}.csv'))
        assignments = pd.read_csv(_verified(root, manifest, f'{folder}/assignments_{tag}.csv')).set_index('PMID')
        metrics = pd.read_csv(_verified(root, manifest, f'{folder}/metrics_{tag}.csv')).set_index('method')
        mapping = pd.read_csv(root / MAPPINGS.format(tag=tag))
        if list(coords) != ['UMAP1', 'UMAP2'] or not np.isfinite(coords.to_numpy()).all():
            raise ValueError(f'{tag}: invalid coordinate array')
        if len(coords) != 14064 or not assignments.index.is_unique:
            raise ValueError(f'{tag}: unexpected row count or duplicate PMID')
        if not assignments.index.equals(pd.Index(mapping.PMID)):
            raise ValueError(f'{tag}: assignment PMID order differs from the frozen coordinate mapping')
        if not np.array_equal(mapping[['UMAP1', 'UMAP2']].to_numpy(), coords.to_numpy()):
            raise ValueError(f'{tag}: coordinates differ from the frozen PMID-keyed export')
        if pmids is not None and not assignments.index.equals(pmids):
            raise ValueError(f'{tag}: assignments are not aligned with the cleaned corpus')
        coords.index = assignments.index
        frame = coords.join(assignments, validate='one_to_one')
        if frame.isna().any().any():
            raise ValueError(f'{tag}: incomplete join')
        for _, method in METHODS:
            col = frame[f'{method}_Cluster']
            counts = col[col != -1].value_counts()
            m = metrics.loc[method]
            if (len(counts), counts.sum(), len(frame) - counts.sum(), counts.max()) != (
                    m.n_topics, m.core_docs, m.noise_docs, m.max_cluster_size):
                raise ValueError(f'{tag} {method}: counts differ from saved metrics')
        xy = coords.to_numpy()
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        ratio = (FIGSIZE_IN[0] * AXES_RECT[2]) / (FIGSIZE_IN[1] * AXES_RECT[3])
        h = 1.06 * max(np.ptp(xy[:, 1]), np.ptp(xy[:, 0]) / ratio)
        half = np.array([ratio * h, h]) / 2
        out[tag] = (frame, np.column_stack((center - half, center + half)))
    return out


def panel_colors(labels, seed):
    """Per-point colours exactly as in the frozen producer (seeded local permutation)."""
    import colorsys
    import numpy as np
    clusters = np.unique(labels[labels != -1])
    palette = list(BASE_PALETTE)
    if len(clusters) > len(palette):
        palette = [colorsys.hls_to_rgb(i / len(clusters), [0.36, 0.51, 0.43][i % 3], [0.72, 0.85][i % 2])
                   for i in range(len(clusters))]
    order = np.random.default_rng(seed).permutation(len(palette))
    colors = {cluster: palette[i] for cluster, i in zip(clusters, order)}
    return [colors.get(c, NOISE) for c in labels]


def render_panel(frame, column, seed, limits, path, dpi=DEFAULT_DPI):
    """Write one PNG panel; return the plotted point count and display positions in points."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    labels = frame[column].to_numpy()
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.5,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'}):
        fig = plt.figure(figsize=FIGSIZE_IN)
        ax = fig.add_axes(AXES_RECT)
        points = ax.scatter(frame.UMAP1, frame.UMAP2, c=panel_colors(labels, seed), s=1.0, linewidths=0)
        ax.set(xlim=limits[0], ylim=limits[1], aspect='equal')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.tick_params(length=2, width=0.5, pad=1.8)
        fig.canvas.draw()
        positions = ax.transData.transform(points.get_offsets()) * 72.0 / fig.dpi
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=dpi, format='png', metadata={'Software': None})
        plt.close(fig)
    # Lossless flattening of the opaque Agg RGBA output to RGB on white (no alpha channel).
    from PIL import Image
    buffer.seek(0)
    image = Image.open(buffer)
    if image.getextrema()[3][0] != 255:
        raise ValueError('Unexpected transparency in rendered panel')
    image.convert('RGB').save(path, format='PNG', dpi=(dpi, dpi), optimize=True)
    return len(labels), positions


def generate(root, *, output_dir=None, dpi=DEFAULT_DPI, stop_words=None):
    """Render all fifteen Figure 4 panels; returns one record per panel."""
    from .config import repository_root
    root = repository_root(root)
    out = Path(output_dir) if output_dir is not None else root / 'Paper/figures'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for row, (tag, (frame, limits)) in enumerate(panel_data(root, stop_words).items()):
        for col, (key, method) in enumerate(METHODS):
            path = out / panel_filename(row, col)
            n, _ = render_panel(frame, f'{method}_Cluster', 100 * row + col, limits, path, dpi)
            records.append(dict(figure=4, panel=LETTERS[3 * row + col], representation=tag, method=method,
                                output=path.name, historical_output=historical_filename(row, col), points=n))
    return records
