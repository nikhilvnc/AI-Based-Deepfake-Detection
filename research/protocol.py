"""Strict source/identity isolation for prepared, aligned face crops."""
import csv
import hashlib
import json
from pathlib import Path


def tokens(value):
    return {v.strip() for v in value.split('|') if v.strip()}


def asset_fingerprint(rows):
    """Bind image AND mask bytes, labels and grouping, not just CSV text."""
    records = []
    for row in rows:
        records.append({k: row.get(k, '') for k in ('path','label','split','source_id','identity_id','dataset','method','mask_path')} |
            {'image_sha256': fingerprint(row['resolved_path']),
             'mask_sha256': fingerprint(row['resolved_mask']) if row['resolved_mask'] else None})
    return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_manifest(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'path', 'label', 'split', 'source_id', 'identity_id', 'dataset', 'method', 'mask_path'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'Missing columns: {sorted(required - set(reader.fieldnames or []))}')
        rows = list(reader)
    if not rows:
        raise ValueError('Empty manifest')
    sources, identities, hashes = {}, {}, set()
    for row in rows:
        if row['label'] not in ('real', 'fake') or row['split'] not in ('train', 'dev', 'calibration', 'test'):
            raise ValueError('Invalid label or split')
        if any(not row[k].strip() for k in ('source_id', 'dataset', 'method', 'path')):
            raise ValueError('Empty required metadata')
        # source_id must group ALL related originals, swaps and derivatives globally.
        for field, seen in [('source_id', sources), ('identity_id', identities)]:
            for key in filter(None, (v.strip() for v in row[field].split('|'))):
                if key in seen and seen[key] != row['split']:
                    raise ValueError(f'{field} leakage: {key}')
                seen[key] = row['split']
        row['resolved_path'] = (path.parent / row['path']).resolve()
        digest = hashlib.sha256(row['resolved_path'].read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError('Duplicate image content')
        hashes.add(digest)
        row['sha256'] = digest
        row['resolved_mask'] = (path.parent / row['mask_path']).resolve() if row['mask_path'] else None
        if row['resolved_mask'] and not row['resolved_mask'].is_file():
            raise ValueError('Missing mask file')
    return rows


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_groups(rows):
    """Connected components prevent shared identities crossing OOF folds."""
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,row in enumerate(rows):
        for field in ('source_id','identity_id'):
            for token in tokens(row[field]):
                key = field,token
                if key in seen:
                    parent[root(i)] = root(seen[key])
                seen[key] = i
    return [str(root(i)) for i in range(len(rows))]
