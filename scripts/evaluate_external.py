"""Evaluate external features using frozen source-domain calibration and policies."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.reliability import predict, FEATURE_SETS
from research.statistics import detection_metrics, risk_coverage, cluster_interval
from research.protocol import independent_groups, fingerprint


def evaluate_external(data, fitted, source_features):
    if data['checkpoint_sha256'] != fitted['checkpoint_sha256'] or data['checkpoint_sha256'] != source_features['checkpoint_sha256']:
        raise ValueError('Checkpoint mismatch')
    if fitted['manifest_sha256'] != source_features['manifest_sha256']:
        raise ValueError('Source fit and source features differ')
    rows = data['findings']
    source_hashes = {r['sha256'] for r in source_features['findings']}
    hashes = [r['sha256'] for r in rows]
    if len(hashes) != len(set(hashes)) or source_hashes.intersection(hashes):
        raise ValueError('Duplicate or source-domain overlapping image')
    if not rows or any(r['split'] != 'test' for r in rows) or {r['label'] for r in rows} != {'real', 'fake'}:
        raise ValueError('External evaluation requires both classes, test-only')
    y = np.array([r['label'] == 'fake' for r in rows], dtype=int)
    score = np.array([r['score'] for r in rows])
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError('Invalid external scores')
    logit = np.log(np.clip(score, 1e-6, 1-1e-6) / np.clip(1-score, 1e-6, 1-1e-6)).reshape(-1, 1)
    calibrated = predict(fitted['calibrator'], logit)
    threshold = fitted['threshold']
    errors = ((calibrated >= threshold) != y).astype(float)
    confidence = np.where(calibrated >= threshold, calibrated, 1-calibrated)
    groups = independent_groups(rows)
    report = dict(checkpoint_sha256=data['checkpoint_sha256'], manifest_sha256=data['manifest_sha256'],
        source_manifest_sha256=fitted['manifest_sha256'], validated_for_deployment=False,
        protocol='No external fitting, threshold selection or model selection', samples=len(rows),
        raw=detection_metrics(y, score, .5), calibrated=detection_metrics(y, calibrated, threshold),
        error_group_bootstrap_95ci=cluster_interval(errors, groups), independent_groups=len(set(groups)),
        ablations={'base_confidence': risk_coverage(errors, confidence)})
    report['raw']['threshold_status'] = 'fixed 0.5'
    report['calibrated']['threshold_status'] = 'frozen OpenForensics calibration threshold'
    for name, fields in FEATURE_SETS.items():
        saved = fitted['ablations'][name]
        if saved['features'] != fields:
            raise ValueError('Reliability feature order mismatch')
        x = np.array([[confidence[i] if field == 'confidence' else row['features'][field]
                       for field in fields] for i, row in enumerate(rows)])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite external features')
        reliability = predict(saved['model'], x)
        cutoff = saved['acceptance_threshold']
        accepted = reliability >= cutoff if cutoff is not None else np.zeros(len(rows), dtype=bool)
        report['ablations'][name] = dict(risk_coverage=risk_coverage(errors, reliability),
            acceptance_threshold=cutoff, accepted=int(accepted.sum()), coverage=float(accepted.mean()),
            accepted_error=float(errors[accepted].mean()) if accepted.any() else None)
    return report


def write_report(result, path):
    lines = ['# External Swappir GPEN LFW/SimSwap evaluation', '',
        'Frozen OpenForensics model, calibration, reliability models and thresholds. No external fitting.', '',
        '| Measure | Raw threshold 0.5 | Frozen calibrated threshold |', '| --- | ---: | ---: |']
    for metric in ('auroc', 'f1', 'fpr', 'fnr', 'brier', 'ece'):
        lines.append(f'| {metric} | {result["raw"][metric]:.4f} | {result["calibrated"][metric]:.4f} |')
    for key in ('raw', 'calibrated'):
        m = result[key]
        lines.append(f'\n{key} accuracy: {(m["tp"]+m["tn"])/m["scored"]:.2%} ({m["scored"]} samples).')
    policy = result['ablations']['evidence_stability']
    lines.extend(['', f'Evidence-stability acceptance policy: {policy}.', '',
        f'Connected source/identity groups: {result["independent_groups"]}. Error bootstrap interval: {result["error_group_bootstrap_95ci"]}.', '',
        'This is a deterministic 500-pair subset, not the full Swappir benchmark. Both classes are GPEN-enhanced; real means no face swap, not an untouched photograph. No mask-localization accuracy is available. Original backbone pretraining overlap and near-duplicate relationships remain unknown. These results do not validate deployment.', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('--fitted', type=Path, required=True)
    parser.add_argument('--source-features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_external(*(json.loads(p.read_text(encoding='utf-8')) for p in
        (args.features, args.fitted, args.source_features)))
    result['fitted_artifact_sha256'] = fingerprint(args.fitted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    write_report(result, args.output.with_suffix('.md'))
    print(f'Saved external results: {args.output}', flush=True)
