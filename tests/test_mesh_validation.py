"""Independent saved-occurrence and official-release regressions for Step 10E."""
import csv
import gzip
import json
import hashlib
import statistics
import subprocess
import sys
import unittest
from pathlib import Path
from collections import Counter,defaultdict
from biodkm import mesh, mapping

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'docs/audits/step10e_mesh'

class MeSHValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dictionary=mesh.load_dictionary(ROOT/'data/ontologies/mesh2024_biodkm_v1.json')
        cls.entries={e['key']:e for e in cls.dictionary['entries']}
        with (AUDIT/'MESH_MAPPING_OCCURRENCE_COMPARISON.csv').open(encoding='utf-8',newline='') as f:cls.rows=list(csv.DictReader(f))

    def test_official_identity_terms_and_all_trees_independent_parser(self):
        # lxml independent of the production ElementTree parser; inspect the
        # whole release and compare every original valid UID and accepted UID.
        from lxml import etree
        requested={e['original']['uid'] for e in self.entries.values()}
        requested.update(e['descriptor']['uid'] for e in self.entries.values() if e['accepted'])
        found={};count=0
        with gzip.open(AUDIT/'sources/desc2024_dated.gz','rb') as stream:
            for event,node in etree.iterparse(stream,events=('end',),tag='DescriptorRecord',resolve_entities=False,no_network=True):
                count+=1;uid=node.findtext('DescriptorUI')
                if uid in requested:
                    found[uid]=(node.findtext('DescriptorName/String'),sorted(set(node.xpath('./TreeNumberList/TreeNumber/text()'))),sorted(set(node.xpath('./ConceptList/Concept/TermList/Term/String/text()'))))
                node.clear()
                while node.getprevious() is not None:del node.getparent()[0]
        self.assertEqual(count,30764)
        for e in self.entries.values():
            if e['accepted']:
                r=e['descriptor'];self.assertEqual((r['heading'],r['trees'],r['terms']),found[r['uid']],e['key'])
        self.assertNotIn('D064364',found)
        with (AUDIT/'MESH_ENTRY_VALIDATION.csv').open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                old=found.get(row['original_uid'])
                self.assertEqual(row['original_uid_exists']=='True',old is not None)
                if old:
                    self.assertEqual(row['original_uid_official_heading'],old[0])
                    self.assertEqual(json.loads(row['original_uid_all_trees']),old[1])
                    self.assertEqual(row['original_tree_valid']=='True',row['original_tree'] in old[1])

    def test_specific_identity_conflicts_and_ambiguities(self):
        self.assertEqual(self.entries['microbiota']['descriptor']['uid'],'D064307')
        self.assertEqual(self.entries['microbiome']['descriptor']['uid'],'D064307')
        self.assertEqual(self.entries['serum']['descriptor']['uid'],'D044967')
        self.assertEqual(self.entries['synucleinopathy']['descriptor']['uid'],'D000080874')
        for key in ('renal','ptau','pet','trial','strain','nfl','csf'):
            self.assertFalse(self.entries[key]['accepted']);self.assertIsNone(self.entries[key]['descriptor'])
        self.assertEqual(self.entries['tau']['status'],'curated_alias')
        self.assertEqual(self.entries['hba1c']['status'],'curated_alias')

    def test_multiple_path_and_branch_protocol(self):
        r=mesh.tree_summary(['C04','C04.100.200','D01.200','D01.200'])
        self.assertEqual(r,dict(depth_min=1,depth_median=2,depth_max=3,branches={'C':.5,'D':.5}))
        tau=mesh.tree_summary(self.entries['tau']['descriptor']['trees'])
        self.assertEqual((tau['depth_min'],tau['depth_median'],tau['depth_max']),(5,5.5,6))
        self.assertEqual(mesh.tree_summary([])['depth_median'],None)

    def test_exact_substring_and_version_boundaries(self):
        self.assertEqual(mesh.exact_match(' HBA1C ',self.dictionary)[1],'curated_alias')
        self.assertEqual(mesh.exact_match('hba',self.dictionary),(None,'unmatched'))
        self.assertEqual(mesh.exact_match('renal',self.dictionary)[1],'ambiguous')
        self.assertEqual(mesh.exact_match('cancerous',self.dictionary),(None,'unmatched'))
        # Terms are evidence, not automatic expansion to new dictionary keys.
        self.assertEqual(mesh.exact_match('Kidney Disease',self.dictionary),(None,'unmatched'))
        self.assertEqual(self.dictionary['release_year'],2024)
        self.assertEqual(len(self.entries),112)
        from unittest.mock import patch
        for field,value in [('schema','unknown'),('protocol','substring'),('release_year',2026),('version','unversioned')]:
            bad=dict(self.dictionary);bad[field]=value
            with patch.object(Path,'read_text',return_value=json.dumps(bad)):
                with self.assertRaises(ValueError):mesh.load_dictionary('not-read.json')

    def test_independent_occurrence_and_aggregate_reconciliation(self):
        groups=defaultdict(list)
        for row in self.rows:groups[row['representation'],row['method']].append(row)
        self.assertEqual(len(self.rows),5835);self.assertEqual(len(groups),15)
        self.assertEqual(len({(r['representation'],r['method'],r['cluster']) for r in self.rows}),389)
        with (AUDIT/'MESH_AGGREGATE_COMPARISON.csv').open(encoding='utf-8',newline='') as f:
            for a in csv.DictReader(f):
                group=groups[a['representation'],a['method']];protocol=a['protocol']
                hits=[r for r in group if r[protocol+'_matched']=='True']
                self.assertEqual(len(hits),int(a['matched']));self.assertEqual(len(group),int(a['evaluated']))
                self.assertAlmostEqual(100*len(hits)/len(group),float(a['rate_pct']))
                self.assertEqual(len({r['keyword'] for r in hits}),int(a['unique_keywords']))
                self.assertEqual(len({r[protocol+'_uid'] for r in hits}),int(a['unique_descriptors']))
                for convention in ('min','median','max'):
                    depths=[float(r[protocol+'_depth_'+convention]) for r in hits if r[protocol+'_depth_'+convention]]
                    self.assertAlmostEqual(statistics.mean(depths),float(a['mean_depth_'+convention]))
                    self.assertAlmostEqual(statistics.median(depths),float(a['median_depth_'+convention]))
                self.assertAlmostEqual(sum(sum(json.loads(r[protocol+'_branch_weights']).values()) for r in hits),len(hits))
        expected=Counter()
        for row in self.rows:
            e,status=mesh.exact_match(row['keyword'],self.dictionary)
            matched=bool(e and e['accepted'])
            self.assertEqual(matched,row['corrected_exact_v1_matched']=='True')
            if matched:
                self.assertEqual(row['corrected_exact_v1_uid'],e['descriptor']['uid'])
                trees=e['descriptor']['trees']
                self.assertEqual(json.loads(row['corrected_exact_v1_trees']),trees)
                depths=[1+t.count('.') for t in trees]
                for convention,value in [('min',min(depths)),('median',statistics.median(depths)),('max',max(depths))]:
                    self.assertEqual(float(row['corrected_exact_v1_depth_'+convention]),value)
                branches=sorted(set(t[0] for t in trees))
                self.assertEqual(json.loads(row['corrected_exact_v1_branch_weights']),{b:1/len(branches) for b in branches})
            expected[matched]+=1
        self.assertEqual(expected[True],1578)

    def test_depth_distributions_and_branch_allocations(self):
        depth_counts=Counter();branch_counts=Counter()
        protocols=('historical_v0','metadata_original_uid_v1','corrected_legacy_keys_v1','corrected_exact_v1','official_exact_v1')
        for r in self.rows:
            for protocol in protocols:
                if r[protocol+'_matched']!='True':continue
                for convention in ('min','median','max'):
                    depth_counts[r['representation'],r['method'],protocol,convention,float(r[protocol+'_depth_'+convention])]+=1
                for branch,mass in json.loads(r[protocol+'_branch_weights']).items():
                    branch_counts[r['representation'],r['method'],protocol,branch]+=mass
        with (AUDIT/'MESH_DEPTH_SENSITIVITY.csv').open(encoding='utf-8',newline='') as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),len(depth_counts))
        for r in records:
            count=depth_counts[r['representation'],r['method'],r['protocol'],r['convention'],float(r['depth'])]
            self.assertEqual(count,int(r['count']));self.assertAlmostEqual(100*count/int(r['denominator']),float(r['pct']))
        with (AUDIT/'MESH_BRANCH_COMPOSITION.csv').open(encoding='utf-8',newline='') as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),len(branch_counts))
        for r in records:
            count=branch_counts[r['representation'],r['method'],r['protocol'],r['branch']]
            self.assertAlmostEqual(count,float(r['allocated_occurrences']))
            self.assertAlmostEqual(100*count/int(r['denominator']),float(r['pct']))

    def test_original_results_and_producer_preserved(self):
        with (AUDIT/'PROTECTED_BEFORE.csv').open(encoding='utf-8',newline='') as f:before={r['path']:r for r in csv.DictReader(f)}
        for rel in ('kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py','evidence_resolution/final_reconciliation/metrics/figure07_occurrences.csv'):
            self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),before[rel]['sha256'])
        dictionary=mapping.load_frozen_dictionary(ROOT/'kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py')
        for row in self.rows:
            key,original,mode=mapping.lexical_match(row['keyword'],dictionary)
            self.assertEqual(key or '',row['original_key']);self.assertEqual(mode,row['historical_mode'])
        self.assertEqual(Counter(r['historical_mode'] for r in self.rows),{'exact':2356,'substring':138,'unmatched':3341})

    def test_import_safety(self):
        code="import sys; sys.path.insert(0,sys.argv[1]); from unittest.mock import patch; from pathlib import Path; import builtins; import io; import socket; import subprocess; from contextlib import ExitStack\nwith ExitStack() as stack:\n for obj,name in [(Path,'write_text'),(Path,'write_bytes'),(Path,'mkdir'),(socket,'create_connection'),(subprocess,'run')]: stack.enter_context(patch.object(obj,name,side_effect=AssertionError('import side effect')))\n import biodkm.mesh,biodkm.mesh_audit,biodkm.mesh_figures\n assert 'matplotlib.pyplot' not in sys.modules\n"
        subprocess.run([sys.executable,'-B','-c',code,str(Path(mesh.__file__).resolve().parents[1])],check=True)

if __name__=='__main__':unittest.main()
