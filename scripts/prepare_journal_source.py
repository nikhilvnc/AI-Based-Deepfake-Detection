"""Prepare a new audited source manifest without changing the original splits."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.protocol import load_manifest, independent_groups, tokens, fingerprint, asset_fingerprint
from research.journal_training import atomic_json


def quarantine(rows, excluded_sources):
    groups = independent_groups(rows)
    bad = {g for r, g in zip(rows, groups) if tokens(r['source_id']) & set(excluded_sources)}
    kept = [r for r, g in zip(rows, groups) if g not in bad]
    removed = [r for r, g in zip(rows, groups) if g in bad]
    return kept, removed


def prepare(source, prior_audit, output):
    output = Path(output)
    if output.exists(): raise ValueError('Use a new preparation directory; preserve prior manifests')
    prior = json.loads(Path(prior_audit).read_text(encoding='utf-8'))
    if prior['source_manifest_sha256'] != fingerprint(source):
        raise ValueError('The reviewed quarantine refers to a different original manifest')
    rows = load_manifest(source)
    kept, removed = quarantine(rows, prior['quarantined_sources'])
    if {r['path'] for r in removed} != set(prior['quarantined_rows']):
        raise ValueError('Quarantined connected families differ from the reviewed record')
    group_rows = defaultdict(list)
    for row, group in zip(kept, independent_groups(kept)):
        group_rows[group].append(row)
    for members in group_rows.values():
        identities = sorted({f'{field}:{token}' for row in members for field in ('source_id', 'identity_id') for token in tokens(row[field])})
        stable = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
        for row in members: row['group_id'] = stable
    for row in kept:
        with Image.open(row['resolved_path']) as image:
            image.load()
            box = json.loads(row['crop_box'])
            if len(box) != 4 or not (0 <= box[0] < box[2] <= int(row['original_width']) and
                                    0 <= box[1] < box[3] <= int(row['original_height'])):
                raise ValueError('Invalid original-coordinate crop box')
            expected = Image.new('L', (box[2]-box[0], box[3]-box[1]))
            expected.thumbnail((320, 320), Image.Resampling.LANCZOS)
            if image.size != expected.size:
                raise ValueError('Stored facial crop dimensions disagree with crop lineage')
    for split in ('train', 'dev', 'calibration', 'test'):
        if {r['label'] for r in kept if r['split'] == split} != {'real', 'fake'}:
            raise ValueError('Both classes required in every source split')
    # All checks finish before writing a new, independent manifest.
    output.mkdir(parents=True)
    fields = [k for k in kept[0] if not k.startswith('resolved')]
    def write_manifest(path, selected):
        with path.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for row in selected:
                writer.writerow({k: row[k] for k in fields} | {
                    'path': str(row['resolved_path']), 'mask_path': str(row['resolved_mask']) if row['resolved_mask'] else ''})
    write_manifest(output/'manifest.csv', kept)
    write_manifest(output/'calibration.csv', [r for r in kept if r['split'] == 'calibration'])
    checked = load_manifest(output/'manifest.csv')
    report = {'original_manifest': str(Path(source).resolve()), 'original_manifest_sha256': fingerprint(source),
              'reviewed_quarantine_sha256': fingerprint(prior_audit), 'manifest_sha256': fingerprint(output/'manifest.csv'),
              'assets_sha256': asset_fingerprint(checked), 'calibration_manifest_sha256': fingerprint(output/'calibration.csv'),
              'counts': dict(Counter(r['split']+'/'+r['label'] for r in kept)),
              'connected_groups_by_split': {s: len({r['group_id'] for r in kept if r['split'] == s}) for s in ('train','dev','calibration','test')},
              'removed_count': len(removed), 'removed_paths': [r['path'] for r in removed],
              'crop_decode_and_lineage_checked': len(kept), 'known_identity_count': len({t for r in kept for t in tokens(r['identity_id'])}),
              'source_test_role': 'previously inspected; excluded from feature extraction and fitting in this stage',
              'split_origin': 'existing project preparation roles; not asserted to be official publisher train/test splits',
              'limitations': ['Reuses prior reviewed near-duplicate screen; not an exhaustive new perceptual audit.',
                             'Unknown identities and pretraining overlap are not resolved by hashes.',
                             'Existing crops were thumbnailed to at most 320 pixels before the study canvas resize.',
                             'Annotations define prepared face crops; live face detection is not evaluated.']}
    atomic_json(output/'audit.json', report)
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'data/research/openforensics/prepared/manifest.csv')
    parser.add_argument('--prior-audit', type=Path, default=ROOT/'output/research/augmentation-pilot-v2-20261102/preparation.json')
    parser.add_argument('--output', type=Path, default=ROOT/'data/research/journal-source-v1')
    args = parser.parse_args(); prepare(args.source, args.prior_audit, args.output)
