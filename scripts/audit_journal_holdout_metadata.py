"""Audit public FF++ sequence relationships; does not acquire or score media."""
import argparse
import hashlib
import json
from pathlib import Path


def audit(splits, conversion):
    parent = {}
    def root(value):
        parent.setdefault(value, value)
        if parent[value] != value: parent[value] = root(parent[value])
        return parent[value]
    def join(first, second):
        parent[root(first)] = root(second)
    roles = {}
    for split, pairs in splits.items():
        for pair in pairs:
            if len(pair) != 2 or pair[0] == pair[1]: raise ValueError('Invalid source/donor pair')
            for seq in pair:
                if seq in roles: raise ValueError('Sequence appears more than once in official splits')
                if seq not in conversion: raise ValueError('Missing source video mapping')
                roles[seq] = split
                # Publisher mapping is YouTube ID followed by segment index.
                video, segment = conversion[seq].split()
                if not segment.isdigit(): raise ValueError('Invalid source segment')
                join('sequence:' + seq, 'video:' + video)
            join('sequence:' + pair[0], 'sequence:' + pair[1])
    groups = {}
    for seq in roles: groups.setdefault(root('sequence:' + seq), []).append(seq)
    components = []
    for members in groups.values():
        members = sorted(members)
        components.append({'group_id': hashlib.sha256(json.dumps(members).encode()).hexdigest(),
                           'sequence_ids': members, 'splits': sorted({roles[s] for s in members})})
    components.sort(key=lambda r: r['group_id'])
    inventory = {}
    for split, pairs in splits.items():
        selected = [g for g in components if split in g['splits']]
        inventory[split] = {'pairs': len(pairs), 'original_sequences': len(pairs) * 2,
                            'connected_components_after_source_video_linkage': len(selected),
                            'components_shared_with_other_official_splits': sum(len(g['splits']) > 1 for g in selected)}
    return {'status': 'metadata_only_no_media_or_inference', 'inventory': inventory,
            'components': components, 'known_identity_metadata_available': False,
            'limitations': ['Sequence and original-video links do not establish distinct people.',
                           'Donor/target identities can merge more groups when known.',
                           'File availability, permission, bytes and fixed crops remain unverified.'],
            'final_holdout_execution_enabled': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[1] / 'output/research/journal-holdout-inventory-20261103')
    args = parser.parse_args()
    files = {name: args.directory / f'ffpp-{name}.json' for name in ('train', 'val', 'test', 'conversion')}
    loaded = {name: json.loads(path.read_text()) for name, path in files.items()}
    report = audit({k: loaded[k] for k in ('train', 'val', 'test')}, loaded['conversion'])
    report['sources'] = {name: {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'url': 'https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/' +
                              ('conversion_dict.json' if name == 'conversion' else f'splits/{name}.json')}
                         for name, path in files.items()}
    report['audit_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (args.directory / 'audit.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report['inventory'], indent=2))
