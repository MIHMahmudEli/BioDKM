"""Versioned NLM descriptor parsing and conservative lexical grounding.

No IO occurs at import. The historical matcher remains in biodkm.mapping.
Descriptor identity does not establish the meaning of a topic occurrence.
"""
from pathlib import Path
import gzip
import json
import statistics
import unicodedata
import xml.etree.ElementTree as ET

SCHEMA = 'biodkm.mesh_dictionary.v1'
PROTOCOL = 'exact_curated_keys_v1'

def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def read_release(path):
    """Parse a complete descriptor XML or gzip without fetching external entities."""
    opener = gzip.open if str(path).endswith('.gz') else open
    records = {}
    with opener(path, 'rb') as stream:
        for event, node in ET.iterparse(stream, events=('end',)):
            if node.tag != 'DescriptorRecord':
                continue
            uid = node.findtext('DescriptorUI')
            if not uid or uid in records:
                raise ValueError('Missing/duplicate descriptor identifier')
            records[uid] = {
                'uid': uid,
                'heading': node.findtext('DescriptorName/String'),
                'descriptor_class': node.attrib.get('DescriptorClass'),
                'terms': sorted({t.text for t in node.findall('./ConceptList/Concept/TermList/Term/String') if t.text}),
                'trees': sorted({t.text for t in node.findall('./TreeNumberList/TreeNumber') if t.text}),
                'scope_notes': [t.text for t in node.findall('./ConceptList/Concept/ScopeNote') if t.text],
            }
            node.clear()
    if not records:
        raise ValueError('No descriptor records')
    return records

def tree_summary(trees):
    """Segment count: C04 is depth 1; no fictitious universal root counted.

    Median across distinct official paths is descriptive. Min/max are retained
    for sensitivity. Each occurrence contributes total branch mass one,
    divided equally among its distinct top-level branches, not among paths.
    """
    trees = sorted(set(trees))
    if not trees:
        return {'depth_min': None, 'depth_median': None, 'depth_max': None, 'branches': {}}
    depths = [len(t.split('.')) for t in trees]
    branches = sorted({t[0] for t in trees})
    return dict(depth_min=min(depths), depth_median=statistics.median(depths),
                depth_max=max(depths), branches={b: 1/len(branches) for b in branches})

def load_dictionary(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema') != SCHEMA or data.get('protocol') != PROTOCOL:
        raise ValueError('Unsupported dictionary/protocol version')
    if data.get('release_year') != 2024 or data.get('version') != 'mesh2024_biodkm_v1.0.0':
        raise ValueError('Unsupported release/dictionary version')
    keys = [normalize(e['key']) for e in data['entries']]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate normalized keys')
    return data

def exact_match(word, dictionary):
    """No substrings, stemming or automatic synonym expansion.

    Official terms are stored for provenance. Only the fixed original 112
    lexical keys are eligible, and unresolved keys remain explicitly withheld.
    """
    key = normalize(word)
    entry = next((e for e in dictionary['entries'] if normalize(e['key']) == key), None)
    if entry is None:
        return None, 'unmatched'
    if not entry['accepted']:
        return entry, 'ambiguous' if entry['status'] == 'ambiguous' else 'unsupported'
    return entry, entry['status']

def validate_dictionary(dictionary, release):
    checks = []
    for e in dictionary['entries']:
        if not e['accepted']:
            if e.get('descriptor') is not None:
                raise ValueError('Withheld key cannot silently receive a descriptor')
            continue
        ref = release[e['descriptor']['uid']]
        for field in ('uid', 'heading', 'terms', 'trees', 'scope_notes', 'descriptor_class'):
            if e['descriptor'][field] != ref[field]:
                raise ValueError(f"{e['key']}: official {field} mismatch")
        checks.append(e['key'])
    return checks
