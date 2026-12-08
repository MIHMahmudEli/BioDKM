"""Explicit CPU-only reconciliation of saved keyword inventories against NLM.

These functions never refit a model or modify a frozen producer/output.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from collections import Counter
from . import mesh, mapping

TAGS = ('tfidf','biobert','pubmedbert','scibert','minilm')
NAMES = ('TF-IDF','BioBERT','PubMedBERT','SciBERT','Sentence-MiniLM')
METHODS = ('KMeans','HDBSCAN','Hierarchical')
PROTOCOLS = ('historical_v0','metadata_original_uid_v1','corrected_legacy_keys_v1','corrected_exact_v1','official_exact_v1')
RELEASE_FILE = 'desc2024_dated.gz'
RELEASE_URL = 'https://nlmpubs.nlm.nih.gov/projects/mesh/2024/xmlmesh/20240101/desc2024.gz'

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def create_dictionary(root, audit, release, dictionary_path=None):
    original = mapping.load_frozen_dictionary(root/'kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py')
    decisions = json.loads((audit/'curation_decisions.json').read_text(encoding='utf-8'))
    source_hash=sha(audit/'sources'/RELEASE_FILE)
    index = {}
    for uid,r in release.items():
        for term in {r['heading'], *r['terms']}:
            index.setdefault(mesh.normalize(term),set()).add(uid)
    entries, validations = [], []
    for key, (uid,tree,heading,depth) in original.items():
        candidates = sorted(index.get(mesh.normalize(key),set()))
        selected = None
        if key in decisions['withheld']:
            status = 'unsupported' if key in decisions['unsupported_keys'] else 'ambiguous'
            reason = decisions['withheld'][key]
        elif key in decisions['aliases']:
            selected, reason = decisions['aliases'][key]; status = 'curated_alias'
        elif key in decisions['explicit_reassignments']:
            selected, reason = decisions['explicit_reassignments'][key]
            assert selected in candidates
            status = 'preferred' if mesh.normalize(key)==mesh.normalize(release[selected]['heading']) else 'entry_term'
        else:
            if candidates != [uid]:
                raise ValueError(f'Unreviewed key: {key}, {candidates}, {uid}')
            selected=uid;status='preferred' if mesh.normalize(key)==mesh.normalize(release[uid]['heading']) else 'entry_term'
            reason='Exact normalized official preferred heading.' if status=='preferred' else 'Exact normalized official entry term; descriptor grouping is not clinical synonym equivalence.'
        rec=release[selected] if selected else None
        old=release.get(uid)
        entry=dict(key=key,original=dict(uid=uid,tree=tree,heading=heading,depth=depth),
                   intended_concept_from_original_heading=heading,accepted=bool(selected),status=status,
                   resolution_reason=reason,exact_lexical_candidates=candidates,descriptor=rec,
                   original_uid_official_record=old,candidate_records=[release[u] for u in candidates],
                   source_release='NLM MeSH 2024 dated 20240101 archive',source_sha256=source_hash,
                   source_xpath=f"/DescriptorRecordSet/DescriptorRecord[DescriptorUI='{selected}']" if selected else None,
                   limitation='Lexical assignment only; no independent expert or context-level validation.')
        entries.append(entry)
        validation=dict(key=key,original_uid=uid,original_heading=heading,original_tree=tree,original_depth=depth,
                        original_uid_exists=old is not None,original_uid_official_heading=old['heading'] if old else '',
                        original_heading_matches_uid=bool(old and mesh.normalize(heading)==mesh.normalize(old['heading'])),
                        original_tree_valid=bool(old and tree in old['trees']),original_depth_matches_segments=depth==len(tree.split('.')),
                        original_uid_all_trees=json.dumps(old['trees'] if old else []),
                        original_uid_official_terms=json.dumps(old['terms'] if old else []),
                        original_uid_scope_notes=json.dumps(old['scope_notes'] if old else []),
                        original_uid_xpath=f"/DescriptorRecordSet/DescriptorRecord[DescriptorUI='{uid}']",
                        intended_concept=heading,selected_uid=selected or '',official_heading=rec['heading'] if rec else '',
                        official_entry_terms=json.dumps(rec['terms'] if rec else []),all_valid_tree_positions=json.dumps(rec['trees'] if rec else []),
                        validated_min_depth=mesh.tree_summary(rec['trees'])['depth_min'] if rec else None,
                        validated_median_depth=mesh.tree_summary(rec['trees'])['depth_median'] if rec else None,
                        validated_max_depth=mesh.tree_summary(rec['trees'])['depth_max'] if rec else None,
                        status=status,accepted=bool(selected),exact_candidates=json.dumps(candidates),reason=reason,
                        source_url=RELEASE_URL,
                        source_xpath=entry['source_xpath'],source_sha256=entry['source_sha256'])
        validations.append(validation)
    assert len(entries)==112
    dictionary=dict(schema=mesh.SCHEMA,version='mesh2024_biodkm_v1.0.0',protocol=mesh.PROTOCOL,
                    release_year=2024,acknowledgement='Courtesy of the U.S. National Library of Medicine',
                    notice='Historical 2024 release, not current MeSH. NLM does not endorse BioDKM.',
                    policy=decisions['policy'],depth_protocol='Median segment count over all distinct official trees; min/max sensitivity; C04 depth 1.',
                    branch_protocol='One occurrence divided equally across distinct top-level branches; no path-count weighting.',entries=entries)
    mesh.validate_dictionary(dictionary,release)
    dump(dictionary_path or root/'data/ontologies/mesh2024_biodkm_v1.json', dictionary)
    return original,dictionary,validations

def reconcile(root, audit, *, output_dir=None):
    import pandas as pd
    root,audit=Path(root),Path(audit)
    out=Path(output_dir) if output_dir is not None else audit
    out.mkdir(parents=True,exist_ok=True)
    dictionary_path=out/'mesh2024_biodkm_v1.json' if output_dir is not None else root/'data/ontologies/mesh2024_biodkm_v1.json'
    release=mesh.read_release(audit/'sources'/RELEASE_FILE)
    assert len(release)==30764
    original,dictionary,validations=create_dictionary(root,audit,release,dictionary_path)
    pd.DataFrame(validations).to_csv(out/'MESH_ENTRY_VALIDATION.csv',index=False)
    entries={e['key']:e for e in dictionary['entries']}
    rows=[]; historical=[]
    for tag,name in zip(TAGS,NAMES):
        path=root/f'evidence_resolution/authoritative_v1/kaggle_outputs/{tag}/topic_keywords_{tag}.csv'
        topics=pd.read_csv(path)
        assert not topics.duplicated(['method','cluster']).any()
        for topic in topics.itertuples():
            words=topic.top15_tfidf.split(', ');assert len(words)==15
            for rank,word in enumerate(words,1):
                key,value,mode=mapping.lexical_match(word,original)
                uid,tree,heading,depth=value if value else (None,)*4
                prefix=tree[0] if tree else None
                base=dict(representation=name,method=topic.method,cluster=topic.cluster,rank=rank,keyword=word)
                historical.append(dict(**base,dictionary_key=key,uid=uid,tree=tree,heading=heading,depth=depth,
                                       branch=(prefix if prefix in 'CDAEG' else 'other') if prefix else None,mode=mode))
                strict,strict_status=mesh.exact_match(word,dictionary)
                if strict_status=='unmatched' and mode=='substring':strict_status='substring_only'
                row=dict(**base,original_key=key or '',historical_mode=mode,strict_status=strict_status)
                changes=[]
                if key:
                    old=release.get(uid)
                    if not old or heading!=old['heading'] or tree not in old['trees'] or depth!=len(tree.split('.')):changes.append('historical_metadata_invalid')
                    if entries[key]['accepted'] and entries[key]['descriptor']['uid']!=uid:changes.append('descriptor_reassigned')
                    if not entries[key]['accepted']:changes.append('lexical_key_withheld')
                if mode=='substring':changes.append('substring_rejected')
                row['change_causes']=';'.join(changes) or 'no_selection_change'
                for protocol in PROTOCOLS:
                    rec=None;trees=[];summary={};selected_uid='';accepted=False
                    if protocol=='historical_v0' and key:
                        accepted=True;selected_uid=uid;trees=[tree]
                        summary=dict(depth_min=depth,depth_median=depth,depth_max=depth,branches={tree[0]:1.})
                    elif protocol=='metadata_original_uid_v1' and key:
                        rec=release.get(uid)
                    elif protocol=='corrected_legacy_keys_v1' and key and entries[key]['accepted']:
                        rec=entries[key]['descriptor']
                    elif protocol in ('corrected_exact_v1','official_exact_v1') and strict and strict['accepted']:
                        if protocol=='corrected_exact_v1' or strict['status']!='curated_alias':rec=strict['descriptor']
                    if rec:
                        selected_uid=rec['uid'];trees=rec['trees'];summary=mesh.tree_summary(trees);accepted=True
                    row[protocol+'_matched']=accepted
                    row[protocol+'_uid']=selected_uid
                    row[protocol+'_trees']=json.dumps(trees)
                    for field in ('depth_min','depth_median','depth_max'):row[protocol+'_'+field]=summary.get(field)
                    row[protocol+'_branch_weights']=json.dumps(summary.get('branches',{}),sort_keys=True)
                rows.append(row)
    historical=pd.DataFrame(historical)
    expected=pd.read_csv(root/'evidence_resolution/final_reconciliation/metrics/figure07_occurrences.csv')
    pd.testing.assert_frame_equal(historical.fillna(''),expected.fillna(''),check_dtype=False)
    data=pd.DataFrame(rows);assert len(data)==5835
    assert data[['representation','method','cluster']].drop_duplicates().shape[0]==389
    data.to_csv(out/'MESH_MAPPING_OCCURRENCE_COMPARISON.csv',index=False)
    aggregates=[];depth_rows=[];branch_rows=[]
    for name in NAMES:
        for method in METHODS:
            group=data[(data.representation==name)&(data.method==method)]
            for protocol in PROTOCOLS:
                hits=group[group[protocol+'_matched']]
                row=dict(representation=name,method=method,protocol=protocol,topics=group.cluster.nunique(),
                         evaluated=len(group),matched=len(hits),rate_pct=100*len(hits)/len(group),
                         unique_keywords=hits.keyword.nunique(),unique_descriptors=hits[protocol+'_uid'].nunique(),
                         with_depth=int(hits[protocol+'_depth_median'].notna().sum()))
                for convention in ('min','median','max'):
                    v=hits[protocol+'_depth_'+convention].dropna()
                    row['mean_depth_'+convention]=v.mean();row['median_depth_'+convention]=v.median()
                    row['lowest_depth_'+convention]=v.min();row['highest_depth_'+convention]=v.max()
                    for depth,count in sorted(Counter(v).items()):
                        depth_rows.append(dict(representation=name,method=method,protocol=protocol,convention=convention,depth=depth,count=count,denominator=len(v),pct=100*count/len(v)))
                for status in ('preferred','entry_term','curated_alias','ambiguous','unsupported','substring_only','unmatched'):
                    row['strict_'+status]=int((group.strict_status==status).sum())
                weights=Counter()
                for item in hits[protocol+'_branch_weights']:
                    weights.update(json.loads(item))
                for branch,count in sorted(weights.items()):
                    branch_rows.append(dict(representation=name,method=method,protocol=protocol,branch=branch,allocated_occurrences=count,denominator=len(hits),pct=100*count/len(hits)))
                aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(out/'MESH_AGGREGATE_COMPARISON.csv',index=False)
    pd.DataFrame(depth_rows).to_csv(out/'MESH_DEPTH_SENSITIVITY.csv',index=False)
    pd.DataFrame(branch_rows).to_csv(out/'MESH_BRANCH_COMPOSITION.csv',index=False)
    xml=gzip.decompress((audit/'sources'/RELEASE_FILE).read_bytes())
    from lxml import etree
    dtd=etree.DTD(str(audit/'sources/nlmdescriptorrecordset_20240101.dtd'))
    # Validate each complete record before clearing it; retain bounded memory.
    validated=0
    with gzip.open(audit/'sources'/RELEASE_FILE,'rb') as stream:
        for event,node in etree.iterparse(stream,events=('end',),tag='DescriptorRecord',resolve_entities=False,no_network=True):
            isolated=etree.fromstring(etree.tostring(node),parser=etree.XMLParser(resolve_entities=False,no_network=True))
            dtd.assertValid(isolated);validated+=1
            parent=node.getparent()
            assert parent.tag=='DescriptorRecordSet' and parent.get('LanguageCode')=='eng'
            node.clear()
            while node.getprevious() is not None:del parent[0]
    assert validated==30764
    provenance=dict(release_year=2024,release_scope='Complete English DescriptorRecordSet; not the separate qualifier or SCR files.',
                    descriptor_count=len(release),descriptor_count_reference='https://www.nlm.nih.gov/oet/ed/mesh/2024/mesh-highlights_508c.pdf (slide 6)',
                    source=json.loads((audit/'sources'/(RELEASE_FILE+'.download.json')).read_text()),
                    uncompressed_bytes=len(xml),uncompressed_sha256=hashlib.sha256(xml).hexdigest(),
                    checks=['HTTP Content-Length equals received bytes','gzip CRC verified by full decompression','complete XML parse','30764 unique DescriptorUI records','all 30764 descriptor subtrees valid against 2024 DTD; root name/language checked'],
                    official_checksum_status='No separate publisher checksum is listed in the retrieved release directory; SHA-256 values are locally computed, not publisher attestations.',
                    dictionary_sha256=sha(dictionary_path),
                    original_producer_sha256=sha(root/'kaggle_experiments/exp7_mesh_ontology/exp7_mesh_ontology.py'),
                    acknowledgement='Courtesy of the U.S. National Library of Medicine',notice='2024 version, not current MeSH; no NLM endorsement.',
                    terms_url='https://www.nlm.nih.gov/databases/download/terms_and_conditions.html',
                    terms_summary='No NLM fees or royalties; acknowledge source, do not imply endorsement, explicitly identify historical version when redistributing.',
                    historical_reproduction='All 5835 rows and all original fields equal frozen figure07_occurrences.csv; no frozen file written.',
                    key_status_counts=dict(Counter(e['status'] for e in dictionary['entries'])),occurrence_status_counts=data.strict_status.value_counts().to_dict())
    dump(out/'MESH_SOURCE_PROVENANCE.json',provenance)
    print(json.dumps({k:provenance[k] for k in ('descriptor_count','key_status_counts','occurrence_status_counts')},indent=2))
    print(pd.DataFrame(aggregates).query("protocol=='corrected_exact_v1'")[['representation','method','matched','rate_pct','median_depth_median','lowest_depth_median','highest_depth_median']].to_string(index=False))

