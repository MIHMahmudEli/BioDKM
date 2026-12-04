"""CPU regressions against saved results, not new experimental fits."""
import importlib,json,math,pkgutil,subprocess,sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import biodkm
from biodkm import config,corpus,preprocessing,metrics,mapping,statistics,clustering,representations,benchmarking,visualization,workflows,artifacts

ROOT=Path(__file__).resolve().parents[1]
MET=ROOT/'evidence_resolution/final_reconciliation/metrics'

class SavedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=corpus.load_corpus(ROOT/'data/pubmed_dataset.csv')
        cls.docs=preprocessing.cleaned_corpus(cls.raw,preprocessing.english_stopwords())
        cls.binary,cls.vocabulary=metrics.binary_basis(cls.docs.tolist())

    def test_corpus_and_primary_means(self):
        self.assertEqual(len(self.raw),14065);self.assertEqual(len(self.docs),14064)
        self.assertNotIn(42089546,self.docs.index)
        rows=workflows.verify_primary(ROOT)
        self.assertEqual(len(rows),15)
        self.assertEqual([r['topics'] for r in rows if r['method']=='HDBSCAN'],[132,88,3,3,113])

    def test_all_389_frozen_topic_scores(self):
        count=0
        for tag in config.TAGS:
            paths=config.primary_paths(ROOT,tag);topics=pd.read_csv(paths['topic_keywords'])
            for r in topics.itertuples():
                with self.subTest(tag=tag,method=r.method,cluster=r.cluster):
                    got=metrics.npmi(r.top15_tfidf.split(', ')[:10],self.binary,self.vocabulary)
                    self.assertAlmostEqual(got,r.npmi,places=12)
                    count+=1
        self.assertEqual(count,389)

    def test_undefined_pair_convention(self):
        from scipy.sparse import csc_matrix
        binary=csc_matrix([[1,0],[0,1]])
        self.assertIsNone(metrics.npmi(['a','b'],binary,{'a':0,'b':1}))
        self.assertEqual(metrics.npmi(['a','b'],binary,{'a':0,'b':1},undefined='minus_one'),-1.)

    def test_preprocessing_and_masked_mean(self):
        self.assertEqual(preprocessing.clean_text('Alpha-beta 12 THE',{'the'}),'alpha beta')
        self.assertEqual(preprocessing.clean_text('Alpha-beta 12 THE',{'the'},'delete'),'alphabeta')
        x=np.array([[[1.,3.],[3.,5.],[100.,200.]]]);mask=np.array([[1,1,0]])
        np.testing.assert_array_equal(representations.masked_mean(x,mask),[[2.,4.]])

    def test_geometric_and_alignment_population_rules(self):
        x=np.array([[0.,0.],[0.,1.],[5.,0.],[5.,1.],[100.,100.]])
        scores=metrics.geometric_scores(x,[0,0,1,1,-1])
        self.assertEqual(scores['documents'],4);self.assertEqual(scores['topics'],2)
        a=metrics.alignment([0,0,1,1,1],[0,0,1,1,-1])
        self.assertEqual(a['purity'],.8)
        b=metrics.alignment([0,0,1,1,1],[0,0,1,1,-1],population=np.array([True]*4+[False]))
        self.assertEqual(b['purity'],1.)

    def test_frozen_dictionary_all_5835_occurrences(self):
        dictionary=mapping.load_frozen_dictionary(ROOT/'kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py')
        self.assertEqual(len(dictionary),112)
        rows=pd.read_csv(MET/'figure07_occurrences.csv').fillna('')
        for r in rows.itertuples():
            key,value,mode=mapping.lexical_match(r.keyword,dictionary)
            self.assertEqual(key or '',r.dictionary_key);self.assertEqual(mode,r.mode)
            if value:self.assertEqual(value[0],r.uid);self.assertEqual(value[1],r.tree)
        self.assertEqual(len(rows),5835)
        # This is literal dictionary regression, not external MeSH validation.

    def test_all_140_affinities_and_bridges(self):
        nodes=pd.read_csv(MET/'figure19_nodes.csv');order=nodes.category.tolist()
        cats=corpus.retrieval_categories(self.raw.PMID, list(zip(order,nodes.raw_documents)))
        expected=pd.read_csv(MET/'figure19_edges.csv')
        bridges=0;edges=0
        for tag in config.TAGS:
            a=pd.read_csv(config.primary_paths(ROOT,tag)['assignments']).set_index('PMID')
            occ=mapping.occupancy(a.HDBSCAN_Cluster,cats,order)
            for row in mapping.signed_edges(occ):
                saved=expected[(expected.representation==tag)&(expected.source_category==row['source'])&(expected.target_category==row['target'])]
                self.assertEqual(len(saved),1)
                self.assertAlmostEqual(row['r'],saved.iloc[0].r,places=12);edges+=1
            bridges+=len(mapping.bridge_topics(occ))
        self.assertEqual(edges,140);self.assertEqual(bridges,203)

    def test_full_document_centroid_repartition(self):
        paths=config.primary_paths(ROOT,'tfidf');a=pd.read_csv(paths['assignments']);x=pd.read_csv(paths['umap']).to_numpy()
        predicted=clustering.centroid_repartition(x,a.HDBSCAN_Cluster.to_numpy())
        saved=pd.read_csv(MET/'figure11_assignments.csv')
        # Identify the all-document centroid row by exact equality, not a guessed row id.
        matches=[c for c in saved.columns if c!='PMID' and saved[c].notna().all() and np.array_equal(predicted,saved[c].to_numpy())]
        self.assertEqual(len(matches),1)
        core=a.HDBSCAN_Cluster.ne(-1)
        self.assertEqual(int(np.sum(predicted[core]!=a.loc[core,'HDBSCAN_Cluster'])),691)

    def test_all_signed_effects_and_holm(self):
        rows=pd.read_csv(MET/'figure17_comparisons.csv')
        np.testing.assert_allclose(statistics.holm_adjust(rows.p_raw),rows.p_holm,atol=1e-12,rtol=0)
        for r in rows.itertuples():
            a=pd.read_csv(config.primary_paths(ROOT,r.a)['topic_keywords']);b=pd.read_csv(config.primary_paths(ROOT,r.b)['topic_keywords'])
            self.assertAlmostEqual(statistics.signed_cohen_d(a[a.method=='HDBSCAN'].npmi,b[b.method=='HDBSCAN'].npmi),r.d,places=12)
        self.assertEqual(statistics.jaccard(['a','b'],['b','c']),1/3)
        draws=statistics.topic_bootstrap([1.,2.,3.],np.random.default_rng(42),draws=1000)
        self.assertEqual(len(draws),1000);self.assertTrue(np.all((draws>=1)&(draws<=3)))

    def test_timing_and_plot_scales(self):
        got=benchmarking.summarize_runs([1.,2.,3.],[100,100,100])
        self.assertAlmostEqual(got['throughput_mean_docs_per_second'],(100+50+100/3)/3)
        self.assertEqual(benchmarking.cuda_allocated_mib(1048576),1.)
        self.assertEqual(visualization.edge_style(-.5),{'width':3.,'color':'#D55E00','style':'dashed'})
        self.assertEqual(visualization.ALGORITHM_MARKERS['HDBSCAN'],'D')

    def test_all_figure_paths_and_historical_resolution(self):
        plan=workflows.figure_plan(ROOT)
        self.assertEqual(len(plan),19);self.assertEqual(sum(len(r['outputs']) for r in plan),102)
        old=artifacts.historical_bytes(ROOT,'FINAL_MANUSCRIPT_AUDIT_REPORT.md')
        self.assertIn(b'Step 10C',old)
        self.assertIn(b'BioDKM',artifacts.historical_bytes(ROOT,'README.md'))
        with self.assertRaises(ValueError):artifacts.historical_bytes(ROOT,'../.env')

    def test_final_figure_filenames_and_compatibility_mapping(self):
        import re
        plan=workflows.figure_plan(ROOT);outputs=[(r['figure'],p) for r in plan for p in r['outputs']]
        for number,path in outputs:self.assertRegex(path,rf'^Paper/figures/fig{number:02d}([a-o]\d?)?_[a-z0-9_]+\.(pdf|png)$')
        self.assertEqual(sorted(p for _,p in outputs if p.endswith('.png')),sorted(p for n,p in outputs if n==4))
        self.assertEqual(sum(p.endswith('.pdf') for _,p in outputs),87)
        self.assertEqual(artifacts.current_figure_path(ROOT,'Paper/figures/fig19a_tfidf_affinity_network.pdf'),'Paper/figures/fig10a_tfidf_affinity_network.pdf')
        self.assertEqual(artifacts.current_figure_path(ROOT,'Paper/figures/fig18a_total_latency.pdf'),'Paper/figures/fig19a_total_latency.pdf')
        self.assertEqual(artifacts.historical_bytes(ROOT,'Paper/figures/fig18a_total_latency.pdf'),(ROOT/'Paper/figures/fig19a_total_latency.pdf').read_bytes())
        self.assertTrue(artifacts.historical_bytes(ROOT,'Paper/figures/fig04_tfidf_kmeans.pdf').startswith(b'%PDF'))
        tex=(ROOT/'Paper/main.tex').read_text(encoding='utf-8')
        self.assertNotIn('fig04_',tex);self.assertNotIn('architecture_authoritative.pdf',tex)
        self.assertIsNone(re.search(r'all[- ]vector',tex,re.I))

    def test_umap_panel_inputs_are_aligned_and_complete(self):
        from biodkm import umap_figures
        from PIL import Image
        data=umap_figures.panel_data(ROOT)
        self.assertEqual(set(data),set(config.TAGS))
        for row,(tag,(frame,limits)) in enumerate(data.items()):
            self.assertEqual(len(frame),14064)
            pmids=pd.read_csv(ROOT/umap_figures.MAPPINGS.format(tag=tag)).PMID
            self.assertTrue(frame.index.equals(pd.Index(pmids)))
            for col in range(3):
                with Image.open(ROOT/'Paper/figures'/umap_figures.panel_filename(row,col)) as image:
                    self.assertEqual((image.mode,image.size[0]),('RGB',1233))
                    self.assertGreaterEqual(image.size[0]/umap_figures.DISPLAY_WIDTH_IN,600)

    def test_imports_are_safe_in_fresh_process(self):
        code="""
import sys,pkgutil
def guard(event,args):
 if event=='open' and isinstance(args[1],str) and any(x in args[1] for x in 'wax+'):raise AssertionError('Import attempted a write')
 if event in ['os.mkdir','os.remove','os.rename','subprocess.Popen','socket.connect']:raise AssertionError(event)
sys.addaudithook(guard)
import biodkm,importlib
for module in pkgutil.iter_modules(biodkm.__path__):importlib.import_module('biodkm.'+module.name)
assert not any(m in sys.modules for m in ['torch','matplotlib.pyplot','umap','hdbscan','transformers'])
print('All package modules imported without writes, process/network calls or optional heavy imports')
"""
        result=subprocess.run([sys.executable,'-B','-c',code],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

if __name__=='__main__':unittest.main()
