"""Read-only evidence checks and manuscript orchestration, separate from methods."""
from pathlib import Path
import json,re,subprocess,shutil
from .config import repository_root,primary_paths,TAGS,METHODS
from .artifacts import sha256,read_csv

def verify_hashes(root,manifest):
    import csv
    root=repository_root(root);records=list(csv.DictReader(Path(manifest).open(encoding='utf-8-sig',newline='')))
    failures=[]
    for row in records:
        path=(root/row['path']).resolve()
        if not path.is_relative_to(root):raise ValueError('Manifest path escapes checkout')
        if not path.is_file() or sha256(path)!=row['sha256']:failures.append(row['path'])
    if failures:raise ValueError('Hash mismatches: '+', '.join(failures))
    return {'verified_files':len(records),'manifest':str(manifest)}

def run_tests(root):
    import unittest
    root=repository_root(root)
    suite=unittest.defaultTestLoader.discover(str(root/'tests'))
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1

def prepare_text(root,output_dir):
    """Explicit resource download with the recorded archive and English-file hashes."""
    import hashlib,io,urllib.request,zipfile
    root=repository_root(root);out=Path(output_dir).resolve()
    if out.is_relative_to(root):raise ValueError('Use an external resource directory')
    record=json.loads((root/'environments/nltk_stopwords_resource.json').read_text())
    with urllib.request.urlopen(record['url'],timeout=60) as response:body=response.read()
    if hashlib.sha256(body).hexdigest()!=record['archive_sha256']:raise ValueError('NLTK archive hash mismatch')
    destination=out/'corpora';destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        for name in archive.namelist():
            if not (destination/name).resolve().is_relative_to(destination):raise ValueError('Unsafe resource archive')
        if archive.testzip() is not None:raise ValueError('NLTK archive CRC mismatch')
        archive.extractall(destination)
    if sha256(destination/'stopwords/english')!=record['english_sha256']:raise ValueError('NLTK English resource hash mismatch')
    return {'resource_dir':str(out),'english_words':record['english_words'],'archive_sha256':record['archive_sha256']}

def verify_primary(root):
    import pandas as pd
    from .metrics import coherence_means
    root=repository_root(root);out=[]
    weighted=pd.read_csv(root/'evidence_resolution/final_reconciliation/metrics/weighted_npmi_and_contamination_sensitivity.csv').set_index(['tag','method'])
    for tag in TAGS:
        paths=primary_paths(root,tag);assign=pd.read_csv(paths['assignments']);topics=pd.read_csv(paths['topic_keywords'])
        if not assign.PMID.is_unique or len(assign)!=14064:raise ValueError('Primary PMID population mismatch')
        for method in METHODS:
            labels=assign[method+'_Cluster'];selected=topics[topics.method==method]
            counts=labels[labels.ne(-1)].value_counts().sort_index()
            sizes=selected.set_index('cluster').n_docs.sort_index()
            if counts.to_dict()!=sizes.to_dict():raise ValueError('Topic document weights differ from assignments')
            values=coherence_means(selected.npmi,selected.n_docs);expected=weighted.loc[(tag,method)]
            for key,field in [('unweighted','unweighted_npmi'),('document_weighted','document_weighted_npmi')]:
                # The reconciliation aggregate CSV records four decimal places;
                # full-precision topic-score reconstruction is tested separately.
                if abs(values[key]-float(expected[field]))>5.01e-5:raise ValueError(f'{tag}/{method}/{key} differs')
            out.append({'tag':tag,'method':method,'topics':len(counts),'documents':int(counts.sum()),**values})
    return out

def figure_plan(root,figure=None):
    root=repository_root(root)
    registry=json.loads((root/'configs/figure_registry.json').read_text())['figures']
    selected=[r for r in registry if figure is None or r['figure']==figure]
    if not selected:raise ValueError('Figure must be in1..19')
    for row in selected:
        if sha256(root/row['producer'])!=row['producer_sha256']:raise ValueError('Frozen figure producer changed')
        for path in row['outputs']+row['shared_sources']+row.get('source_files',[]):
            if not (root/path).is_file():raise FileNotFoundError(path)
    return selected

def build_manuscript(root,output_dir):
    """Compile twice into an explicit isolated build directory; never overwrite audited PDF."""
    root=repository_root(root);out=Path(output_dir).resolve()
    if out==root/'Paper':raise ValueError('Use an isolated build directory to preserve the audited PDF')
    out.mkdir(parents=True,exist_ok=True)
    exe=shutil.which('pdflatex')
    if not exe:raise FileNotFoundError('pdflatex is not installed')
    for run in [1,2]:
        with (out/f'compile_{run}.txt').open('wb') as log:
            result=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error','-recorder',f'-output-directory={out}','main.tex'],cwd=root/'Paper',stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'LaTeX pass{run} failed; see {out}/compile_{run}.txt')
    text=(out/'main.log').read_text(errors='replace')
    failures=[pattern for pattern in ['There were undefined references','undefined citations','multiply defined','destination with the same identifier'] if pattern in text]
    if failures:raise RuntimeError('Unresolved LaTeX diagnostics: '+', '.join(failures))
    return {'pdf':str(out/'main.pdf'),'passes':2,'overfull':len(re.findall('Overfull',text)),
            'underfull':len(re.findall('Underfull',text)),'source_sha256':sha256(root/'Paper/main.tex')}
