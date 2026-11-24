"""Bounded pHash candidate screen; does not identify people or run classifiers."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def phash(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    values = cv2.dct(gray)[:8, :8].reshape(-1)
    bits = values > np.median(values[1:])
    bits[0] = False  # Do not use brightness/DC as a similarity bit.
    return np.packbits(bits).tobytes()


def main():
    output = ROOT / 'output/research/journal-cross-dataset-audit-20261103'
    output.mkdir(parents=True, exist_ok=False)
    source_path = ROOT / 'data/research/journal-source-v1/manifest.csv'
    external_path = ROOT / 'data/research/deepfaketimit/fixed-crops-v1/manifest.json'
    with source_path.open(newline='', encoding='utf-8') as f: source = list(csv.DictReader(f))
    external = json.loads(external_path.read_text())
    external = [r for r in external if r['status'] == 'prepared']
    specification = {'method': '32px grayscale LANCZOS; cv2 DCT 8x8; median AC threshold; DC bit zero',
                     'candidate_hamming_threshold': 4, 'source_manifest_sha256': sha(source_path),
                     'external_manifest_sha256': sha(external_path), 'script_sha256': sha(Path(__file__)),
                     'pillow': Image.__version__, 'opencv': cv2.__version__,
                     'selection_or_classifier_scores_used': False}
    (output / 'screening-specification.json').write_text(json.dumps(specification, indent=2), encoding='utf-8')
    cv2.setNumThreads(1)
    signatures = []; lineage = []
    for i, row in enumerate(source):
        path = Path(row['path'])
        if sha(path) != row['sha256']: raise ValueError('Source bytes changed')
        signatures.append(list(phash(path)))
        lineage.append({'sample_id': row['sha256'], 'group_id': row['group_id'], 'split': row['split']})
        if (i + 1) % 2000 == 0: print(f'Source signatures {i+1}/{len(source)}', flush=True)
    signatures = np.asarray(signatures, dtype=np.uint8)
    lookup = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    candidates = []; external_signatures = []; minima = []
    for row in external:
        path = Path(row['crop_path'])
        if sha(path) != row['crop_sha256']: raise ValueError('External crop changed')
        signature = list(phash(path))
        distances = lookup[signatures ^ np.array(signature, dtype=np.uint8)].sum(axis=1)
        minima.append(int(distances.min()))
        external_signatures.append({'sample_id': row['sample_id'], 'signature': signature})
        for i in np.flatnonzero(distances <= 4):
            candidates.append({'source_sample_id': source[i]['sha256'], 'source_path': source[i]['path'],
                               'source_split': source[i]['split'], 'external_sample_id': row['sample_id'],
                               'external_path': row['crop_path'], 'hamming_distance': int(distances[i])})
    (output / 'signatures.json').write_text(json.dumps({'source': [dict(r, signature=v.tolist()) for r, v in zip(lineage, signatures)],
                                                      'external': external_signatures}), encoding='utf-8')
    report = {'source_images': len(source), 'external_prepared_crops': len(external),
              'cross_dataset_comparisons': len(source) * len(external), 'candidates': candidates,
              'minimum_cross_dataset_distance': min(minima),
              'status': 'manual_candidate_review_required' if candidates else 'no_candidates_at_predeclared_threshold',
              'known_cross_dataset_group_overlap': False, 'identity_overlap_resolved': False,
              'specification_sha256': sha(output / 'screening-specification.json'),
              'signatures_sha256': sha(output / 'signatures.json'),
              'limitations': ['Heuristic screen has unmeasured sensitivity; no proof of complete duplicate removal.',
                             'Earlier source duplicate-family audit is retained; this screen covers source versus new external crops only.',
                             'Unknown source identities, re-encoding/crop changes and pretrained encoder overlap remain unresolved.'],
              'deepfake_classifier_inference': False}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'candidates'}, indent=2))


if __name__ == '__main__': main()
