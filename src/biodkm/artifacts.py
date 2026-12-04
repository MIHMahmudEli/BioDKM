"""Hashing and backward traceability through the cleanup migration map."""
from pathlib import Path,PurePosixPath
import csv,hashlib,zipfile

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

FIGURE_MIGRATION='docs/audits/final_layout_optimization/FIGURE_FILENAME_MIGRATION_MAP.csv'

def figure_migration(root,original_path):
    """Return the final-layout filename-migration row for a former Paper/figures path, or None.

    Renamed panels keep identical bytes; the original Figure 4 vector PDFs are ZIP members.
    """
    mapping=Path(root)/FIGURE_MIGRATION
    if not mapping.exists():return None
    return next((r for r in read_csv(mapping) if r['old_path']==str(original_path).replace('\\','/')),None)

def current_figure_path(root,original_path):
    """Active final-numbered asset path for a former figure path (raster replacement for Figure 4)."""
    row=figure_migration(root,original_path)
    return row['new_path'] if row else None

def historical_bytes(root,relative_path):
    """Read an original artifact from its preserved path, relocation or ZIP member.

    Never executes historical code or silently substitutes a similar artifact.
    """
    root=Path(root).resolve();relative_path=str(relative_path).replace('\\','/')
    p=PurePosixPath(relative_path)
    if p.is_absolute() or '..' in p.parts or ':' in relative_path:raise ValueError('Expected repository-relative path')
    mapping=root/'docs/audits/step10d/REPOSITORY_PATH_MIGRATION_MAP.csv'
    row=next((r for r in read_csv(mapping) if r['original_path']==relative_path),None) if mapping.exists() else None
    if row is None:
        figure=figure_migration(root,relative_path)
        if figure:
            if figure['archive_member']:
                with zipfile.ZipFile(root/figure['archive_path']) as archive:data=archive.read(figure['archive_member'])
            else:data=(root/figure['new_path']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=figure['old_sha256']:raise ValueError('Historical artifact hash mismatch')
            return data
    if row and row.get('archive_member'):
        with zipfile.ZipFile(root/row['final_path']) as archive:data=archive.read(row['archive_member'])
    else:
        data=(root/(row['final_path'] if row else relative_path)).read_bytes()
    if row and hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Historical artifact hash mismatch')
    return data
