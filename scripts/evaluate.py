"""Offline labeled-image evaluation. Does not activate thresholds in the app.

CSV columns: path,label,split,source_id (label: real/fake; split: dev/test).
Paths are relative to the manifest; source_id groups all frames/derivatives.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import MODEL_ID, REVISION, detector
from backend.media import decode_image, find_faces


def load_manifest(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not {'path', 'label', 'split', 'source_id'} <= set(reader.fieldnames or []):
            raise ValueError('Manifest needs path,label,split,source_id columns.')
        rows = list(reader)
    sources, contents, paths = {}, {}, set()
    if not rows:
        raise ValueError('Manifest is empty.')
    for row in rows:
        if row['label'] not in {'real', 'fake'} or row['split'] not in {'dev', 'test'} or not row['source_id'].strip():
            raise ValueError('Each row needs real/fake label, dev/test split, and nonempty source_id.')
        file = (path.parent / row['path']).resolve()
        if file in paths:
            raise ValueError('Duplicate image path in manifest.')
        paths.add(file)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if row['source_id'] in sources and sources[row['source_id']] != row['split']:
            raise ValueError('Source leakage: one source_id occurs in both dev and test.')
        if digest in contents:
            raise ValueError('Duplicate file content; remove repeated images across the manifest.')
        sources[row['source_id']] = row['split']
        contents[digest] = row['split']
        row['resolved_path'] = file
    return rows


def metrics(rows, threshold=0.5):
    scored = [r for r in rows if r.get('score') is not None]
    y = np.array([r['label'] == 'fake' for r in scored], dtype=bool)
    scores = np.array([r['score'] for r in scored], dtype=float)
    pred = scores >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    auc = None
    if y.any() and (~y).any():
        # Mann–Whitney statistic with average ranks for tied scores.
        order = np.argsort(scores)
        ranks = np.empty(len(scores), dtype=float)
        i = 0
        while i < len(order):
            j = i+1
            while j < len(order) and scores[order[j]] == scores[order[i]]:
                j += 1
            ranks[order[i:j]] = (i+1+j)/2
            i = j
        positives = int(y.sum())
        auc = float((ranks[y].sum()-positives*(positives+1)/2)/(positives*(~y).sum()))
    return {'total': len(rows), 'scored': len(scored), 'unsupported_or_failed': len(rows)-len(scored),
            'coverage': len(scored)/len(rows) if rows else 0,
            'threshold': threshold, 'threshold_status': 'fixed diagnostic value, not selected or validated',
            'auroc': auc, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'fpr': fp/(fp+tn) if fp+tn else None,
            'fnr': fn/(fn+tp) if fn+tp else None,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/evaluation.json'))
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    findings = []
    for i, row in enumerate(rows):
        finding = {k:v for k,v in row.items() if k != 'resolved_path'}
        finding['score'] = None
        try:
            image = decode_image(row['resolved_path'].read_bytes())
            faces = find_faces(image)
            finding['detected_faces'] = len(faces)
            if faces:
                finding['score'] = max(detector.predict(f['crop']) for f in faces[:4])
            else:
                finding['error'] = 'No frontal face detected'
        except Exception as exc:
            finding['error'] = f'{type(exc).__name__}: {exc}'
        findings.append(finding)
        print(f'Processed {i+1}/{len(rows)}', flush=True)
    report = {'model_id': MODEL_ID, 'revision': REVISION, 'thresholds_activated': False,
              'note': 'Diagnostic 0.5 threshold only; source-disjoint manifest is required. Accuracy and calibration require representative licensed data.',
              'splits': {split: metrics([r for r in findings if r['split'] == split]) for split in ['dev', 'test']},
              'findings': findings}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved evaluation to {args.output}; app verdict thresholds remain unchanged.')


if __name__ == '__main__':
    main()
