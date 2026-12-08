"""Verify public PMID-only affinities and saved timing inventory, without text."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from biodkm import config,mapping,workflows

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
 assert not (root/'data/pubmed_dataset.csv').exists(),'This check is specifically corpus-free'
 met=root/'evidence_resolution/final_reconciliation/metrics'
 prov=pd.read_csv(root/'data/provenance/pmid_retrieval_categories.csv');assert len(prov)==14065 and prov.PMID.is_unique
 nodes=pd.read_csv(met/'figure19_nodes.csv');order=nodes.category.tolist()
 assert prov.groupby('reconstructed_retrieval_category').size().reindex(order).tolist()==nodes.raw_documents.tolist()
 categories=prov.set_index('PMID').reconstructed_retrieval_category
 expected=pd.read_csv(met/'figure19_edges.csv');count=0;bridges=0
 for tag in config.TAGS:
  assignment=pd.read_csv(config.primary_paths(root,tag)['assignments']).set_index('PMID')
  assert set(assignment.index).issubset(categories.index)
  occupancy=mapping.occupancy(assignment.HDBSCAN_Cluster,categories,order)
  for e in mapping.signed_edges(occupancy):
   row=expected[(expected.representation==tag)&(expected.source_category==e['source'])&(expected.target_category==e['target'])]
   assert len(row)==1 and abs(float(row.iloc[0].r)-e['r'])<1e-12
   count+=1
  bridges+=len(mapping.bridge_topics(occupancy))
 assert count==140 and bridges==203
 timing=pd.read_csv(met/'figure18_runs.csv')
 assert len(timing)==75 and not timing.duplicated(['representation','N','repeat']).any()
 assert timing.representation.nunique()==5 and timing.N.nunique()==5
 assert set(timing.repeat)=={1,2,3} and set(timing.groupby(['representation','N']).size())=={3}
 assert np.isfinite(timing.total_seconds).all() and (timing.total_seconds>0).all()
 result=dict(scope='public candidate inputs only; no corpus, feature matrix or review_only access',pmids=14065,verified_signed_edges=count,verified_bridge_topics=bridges,primary_configurations=len(workflows.verify_primary(root)),saved_timing_inventory=75,timing_scope='Inventory keys and positive finite recorded totals only; no new measurement or full timing recomputation',fresh_experiments=False)
 a.report.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
