"""Reproduce stored crops from frozen coordinates and audit paired coverage."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = ROOT / 'data/research/deepfaketimit/fixed-crops-v1'
    freeze = json.loads((folder / 'crop-preparation-freeze.json').read_text())
    for filename, digest in freeze['code_sha256'].items():
        if sha(ROOT / filename) != digest: raise ValueError('Crop implementation changed')
    if sha(ROOT / 'research/configs/journal_open_holdout_preparation_v1.json') != freeze['rules_sha256']:
        raise ValueError('Crop rule changed')
    manifest_path = folder / 'manifest.json'
    rows = json.loads(manifest_path.read_text())
    report = json.loads((folder / 'report.json').read_text())
    if sha(manifest_path) != report['manifest_sha256']: raise ValueError('Crop manifest changed')
    inputs_path = ROOT / 'data/research/deepfaketimit/prepared-inputs/inputs.json'
    if sha(inputs_path) != freeze['input_manifest_sha256']: raise ValueError('Baseline inputs changed')
    inputs = json.loads(inputs_path.read_text())
    baseline = {(r['original_subject'], r['utterance']): r for r in inputs}
    expected = {(s, u, c) for s, u in baseline for c in ('real', 'fake')}
    found = set(); paired = {}; pixel_verified = 0
    for row in rows:
        key = (row['original_subject'], row['utterance'], row['label'])
        if key in found or key not in expected: raise ValueError('Duplicate/unexpected crop record')
        found.add(key)
        original = baseline[key[:2]]
        if row['group_id'] != original['group_id'] or row['baseline_frame_sha256'] != original[row['label'] + '_sha256']:
            raise ValueError('Crop lineage differs')
        paired.setdefault(key[:2], []).append(row)
        if row['status'] == 'prepared':
            path, frame = Path(row['crop_path']), Path(row['baseline_frame_path'])
            if sha(path) != row['crop_sha256'] or sha(frame) != row['baseline_frame_sha256']:
                raise ValueError('Frame/crop fingerprint differs')
            with Image.open(frame) as image, Image.open(path) as crop:
                if not np.array_equal(np.asarray(image.convert('RGB').crop(tuple(row['crop_box']))), np.asarray(crop)):
                    raise ValueError('Crop pixels differ from frozen box')
            pixel_verified += 1
        elif row['status'] != 'failed' or not row['error'] or row['crop_path'] is not None:
            raise ValueError('Invalid explicit crop failure')
    if found != expected: raise ValueError('Missing eligible records')
    for pair in paired.values():
        if any(pair[0][k] != pair[1][k] for k in ('crop_box', 'status', 'error', 'group_id')):
            raise ValueError('Paired geometry/eligibility differs')
    counts = {label: {'eligible': sum(r['label'] == label for r in rows),
                      'prepared': sum(r['label'] == label and r['status'] == 'prepared' for r in rows),
                      'failed': sum(r['label'] == label and r['status'] == 'failed' for r in rows)}
              for label in ('real', 'fake')}
    if counts != report['by_class']: raise ValueError('Coverage report does not reproduce')
    result = {'verified': True, 'eligible_records': len(rows), 'pixel_reproduced_crops': pixel_verified,
              'by_class': counts, 'known_groups': len({r['group_id'] for r in rows}),
              'groups_with_prepared_crops': len({r['group_id'] for r in rows if r['status'] == 'prepared'}),
              'manifest_sha256': sha(manifest_path), 'crop_report_sha256': sha(folder / 'report.json'),
              'deepfake_classifier_inference': False, 'final_holdout_execution_enabled': False}
    output = ROOT / 'output/research/journal-open-holdout-v1-20261103/crop-verification.json'
    with output.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
