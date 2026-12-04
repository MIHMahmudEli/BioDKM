"""Checksum-verified release materialization. Standard library; no model execution.

Rows served by the code repository (distribution "github") are verified in the checkout and never
downloaded. Rows served by the dataset repository are copied from local objects or downloaded from an
immutable published revision. Withheld rows (manuscript, corpus, restricted arrays) are reported as
withheld, not as failures of the published release.
"""
import argparse,csv,hashlib,json,os,shutil,tempfile,urllib.request
from pathlib import Path,PurePosixPath

DATASET_REPOSITORY='MohsinElis/BioDKM'
PUBLISHED='ready'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def safe(root,name):
 path=PurePosixPath(name)
 if path.is_absolute() or '..' in path.parts or ':' in name:raise ValueError('Unsafe artifact path')
 target=(root/Path(*path.parts)).resolve()
 if not target.is_relative_to(root):raise ValueError('Artifact path escapes destination')
 return target
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['materialize','verify'])
 p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'release/ARTIFACT_SHA256_MANIFEST.csv')
 p.add_argument('--destination',type=Path,required=True);p.add_argument('--objects',type=Path)
 p.add_argument('--revision',help='Published dataset commit SHA; never an invented revision')
 p.add_argument('--repository',default=DATASET_REPOSITORY,help='Hugging Face dataset repository id')
 p.add_argument('--supplement',type=Path,help='Private, lawfully obtained held objects; never uploaded by this command')
 p.add_argument('--corpus',type=Path,help='Lawfully obtained exact original CSV; no automatic copyrighted-text download')
 p.add_argument('--report',type=Path);a=p.parse_args(argv)
 root=a.destination.resolve();rows=list(csv.DictReader(a.manifest.open(encoding='utf-8-sig',newline='')));result=[]
 if a.revision and (len(a.revision)!=40 or any(c not in '0123456789abcdef' for c in a.revision)):raise ValueError('Use a genuine 40-character published revision')
 if not a.objects and not a.revision and a.action=='materialize':raise ValueError('Supply local objects or a published revision')
 for r in rows:
  target=safe(root,r['path']);status='missing'
  if target.is_file():
   if sha(target)!=r['sha256']:raise ValueError('Existing file checksum mismatch: '+r['path'])
   status='verified'
  elif a.action=='materialize' and r['distribution']!='github':
   source=None;url=None
   if r['status']=='external-corpus' and a.corpus:source=a.corpus
   elif r['status']==PUBLISHED and r['object_path']:
    if a.objects:source=safe(a.objects.resolve(),r['object_path'])
    else:url=f'https://huggingface.co/datasets/{a.repository}/resolve/{a.revision}/{r["object_path"]}'
   elif a.supplement and r['object_path']:source=safe(a.supplement.resolve(),r['object_path'])
   if source is not None and not source.is_file():source=None
   if source is not None or url:
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.biodkm-',dir=target.parent);os.close(fd);temp=Path(temp)
    try:
     if source:shutil.copyfile(source,temp)
     else:
      with urllib.request.urlopen(url,timeout=120) as response,temp.open('wb') as out:shutil.copyfileobj(response,out)
     if sha(temp)!=r['sha256'] or temp.stat().st_size!=int(r['bytes']):raise ValueError('Downloaded/copied artifact checksum mismatch: '+r['path'])
     os.replace(temp,target);status='materialized'
    finally:temp.unlink(missing_ok=True)
  if status=='missing' and r['status']!=PUBLISHED:status='withheld'
  result.append(dict(path=r['path'],status=status,release_status=r['status'],distribution=r['distribution']))
 missing=[r for r in result if r['status']=='missing']
 summary=dict(files=len(rows),verified=sum(r['status'] in ('verified','materialized') for r in result),
              withheld=sum(r['status']=='withheld' for r in result),missing_published=missing,
              dataset_repository=a.repository,network_revision=a.revision,
              scope='Checksummed bytes, not scientific refitting or license certification')
 if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(summary,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in summary.items() if k!='missing_published'},indent=2));print('Missing published artifacts:',len(missing))
 return 2 if missing else 0
if __name__=='__main__':raise SystemExit(main())
