"""Run unchanged maintained test methods with explicit missing-input skips.

Only the unconditional corpus setup is deferred for corpus-independent methods.
No assertions are changed. No private supplement or corpus is opened implicitly.
"""
import argparse,csv,importlib,json,sys,unittest
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
 sys.path.insert(0,str(root/'tests'))
 saved=importlib.import_module('test_saved_evidence');mesh=importlib.import_module('test_mesh_validation');interfaces=importlib.import_module('test_reproduction_interfaces');checkout=importlib.import_module('test_public_checkout')
 assert saved.ROOT==root
 manifest=list(csv.DictReader((root/'release/ARTIFACT_SHA256_MANIFEST.csv').open(encoding='utf-8')))
 withheld={r['path'] for r in manifest if r['status']!='ready'}
 registry=json.loads((root/'configs/figure_registry.json').read_text())['figures']
 figure_inputs={p for r in registry for p in [r['producer'],*r['outputs'],*r['shared_sources'],*r.get('source_files',[])]}
 blocked_figures=sorted(p for p in figure_inputs if not (root/p).is_file())
 assert set(blocked_figures).issubset(withheld),'Unexpected missing figure input'
 needs_corpus={'test_corpus_and_primary_means','test_all_389_frozen_topic_scores','test_all_140_affinities_and_bridges'}
 has_corpus=(root/'data/pubmed_dataset.csv').is_file()
 needs_manuscript={'test_final_figure_filenames_and_compatibility_mapping','test_umap_panel_inputs_are_aligned_and_complete'}
 has_manuscript=(root/'Paper/main.tex').is_file()
 class PublicSavedEvidence(saved.SavedEvidenceTests):
  @classmethod
  def setUpClass(cls):
   if has_corpus:super().setUpClass()
  def setUp(self):
   if self._testMethodName in needs_corpus and not has_corpus:self.skipTest('Requires lawfully supplied exact frozen corpus; not included in public candidate')
   if self._testMethodName in needs_manuscript and not has_manuscript:self.skipTest('Requires the private manuscript source and final figure assets; withheld until submission')
   if self._testMethodName=='test_all_figure_paths_and_historical_resolution' and blocked_figures:self.skipTest('Requires withheld figure dependencies: '+', '.join(blocked_figures))
 suite=unittest.TestSuite()
 for cls in (PublicSavedEvidence,mesh.MeSHValidationTests,interfaces.ReproductionInterfaces,checkout.PublicCheckoutTests):suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
 class Recorded(unittest.TextTestResult):
  def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.records=[]
  def addSuccess(self,t):super().addSuccess(t);self.records.append(dict(test=t._testMethodName,status='passed',reason=''))
  def addSkip(self,t,reason):super().addSkip(t,reason);self.records.append(dict(test=t._testMethodName,status='requires external corpus' if t._testMethodName in needs_corpus else 'requires withheld manuscript' if t._testMethodName in needs_manuscript else 'requires restricted artifact',reason=reason))
  def addError(self,t,e):super().addError(t,e);self.records.append(dict(test=t._testMethodName,status='error',reason=self._exc_info_to_string(e,t)))
  def addFailure(self,t,e):super().addFailure(t,e);self.records.append(dict(test=t._testMethodName,status='failed',reason=self._exc_info_to_string(e,t)))
 result=unittest.TextTestRunner(verbosity=2,resultclass=Recorded).run(suite)
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(scope='supplied root only; no private supplementation',tests_discovered=result.testsRun,passed=sum(r['status']=='passed' for r in result.records),skipped=len(result.skipped),errors=len(result.errors),failures=len(result.failures),tests=result.records,figure_missing_inputs=blocked_figures,complete_public_reproduction=False,corpus_present=has_corpus),indent=2))
 return 0 if result.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
