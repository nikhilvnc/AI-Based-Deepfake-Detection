"""Calibrate on calibration data, cross-fit reliability on dev, evaluate locked test."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from research.reliability import FEATURE_SETS, fit, predict, cross_fit
from research.statistics import detection_metrics, select_threshold, risk_coverage, cluster_interval, acceptance_threshold
from research.protocol import independent_groups


def evaluate(data):
    rows = data['findings']
    groups = {}
    hashes = set()
    for row in rows:
        if row['label'] not in ('real','fake') or row['split'] not in ('dev','calibration','test'):
            raise ValueError('Invalid feature row label or split')
        if not row['source_id'].strip():
            raise ValueError('Missing source group')
        if not all(np.isfinite(row[k]) and 0 <= row[k] <= 1 for k in ('score','mean_score')):
            raise ValueError('Invalid detector score')
        if not all(np.isfinite(row['features'][f]) for f in FEATURE_SETS['evidence_stability']):
            raise ValueError('Nonfinite feature')
        for field in ('source_id','identity_id'):
            for group in filter(None,row[field].split('|')):
                key = field,group
                if key in groups and groups[key] != row['split']:
                    raise ValueError('Cross-split source/identity leakage')
                groups[key] = row['split']
        if row['sha256'] in hashes:
            raise ValueError('Duplicate sample hash')
        hashes.add(row['sha256'])
    parts = {split:[r for r in rows if r['split'] == split] for split in ('dev','calibration','test')}
    if any({r['label'] for r in part} != {'real','fake'} for part in parts.values()):
        raise ValueError('dev, calibration and test must each contain both classes')
    labels = {s:np.array([r['label']=='fake' for r in part],int) for s,part in parts.items()}
    score = {s:np.array([r['score'] for r in part]) for s,part in parts.items()}
    logit = lambda p: np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6)).reshape(-1,1)
    calibrator = fit(logit(score['calibration']),labels['calibration'])
    calibrated = {s:predict(calibrator,logit(p)) for s,p in score.items()}
    threshold = select_threshold(labels['calibration'],calibrated['calibration'])
    errors = {s:((p >= threshold) != labels[s]).astype(float) for s,p in calibrated.items()}
    confidence={s:np.where(p>=threshold,p,1-p) for s,p in calibrated.items()}
    report = {'schema':1,'checkpoint_sha256':data['checkpoint_sha256'], 'manifest_sha256':data['manifest_sha256'],
              'validated_for_deployment':False,'calibrator':calibrator,'threshold':threshold,
              'test':detection_metrics(labels['test'],calibrated['test'],threshold),
              'ablations':{}, 'note':'Research results only. No app thresholds activated. Test data must remain locked across experiment selection.'}
    report['raw_test']=detection_metrics(labels['test'],score['test'],.5)
    report['raw_test']['threshold_status']='fixed diagnostic threshold'
    report['test']['error_source_bootstrap_95ci'] = cluster_interval(errors['test'],[r['source_id'] for r in parts['test']])
    report['confidence_definition']='Calibrated probability assigned to the verdict at the calibration-selected classification threshold'
    report['ablations']['base_confidence'] = risk_coverage(errors['test'],confidence['test'])
    averaged = {s:np.array([r['mean_score'] for r in part]) for s,part in parts.items()}
    average_threshold = select_threshold(labels['calibration'],averaged['calibration'])
    report['probe_averaging'] = detection_metrics(labels['test'],averaged['test'],average_threshold)
    report['ablations']['probe_averaging'] = risk_coverage((averaged['test'] >= average_threshold) != labels['test'],np.where(averaged['test']>=average_threshold,averaged['test'],1-averaged['test']))
    for name,fields in FEATURE_SETS.items():
        x = {s:np.array([[confidence[s][i] if f=='confidence' else r['features'][f] for f in fields]
                        for i,r in enumerate(part)]) for s,part in parts.items()}
        oof, model = cross_fit(x['dev'],1-errors['dev'],independent_groups(parts['dev']))
        reliability = predict(model,x['test'])
        acceptance = acceptance_threshold(errors['calibration'],predict(model,x['calibration']))
        report['ablations'][name] = {'features':fields,'model':model,
            'development_oof_brier':float(np.mean((oof-(1-errors['dev']))**2)),
            'test_reliability_brier':float(np.mean((reliability-(1-errors['test']))**2)),
            'acceptance_threshold':acceptance,
            'risk_coverage':risk_coverage(errors['test'],reliability)}
        if name == 'evidence_stability':
            accepted=(reliability>=acceptance) if acceptance is not None else np.zeros(len(reliability),dtype=bool)
            report['selective_policy']={'maximum_calibration_risk':.1,'minimum_calibration_samples':20,
                'acceptance_threshold':acceptance,'test_accepted':int(accepted.sum()),
                'test_coverage':float(accepted.mean()),
                'test_accepted_error':float(errors['test'][accepted].mean()) if accepted.any() else None}
            report['test_decisions'] = [
                {'path':row['path'] if 'path' in row else row['sha256'],
                 'calibrated_risk':float(risk), 'estimated_reliability':float(rel),
                 'verdict':('Inconclusive' if acceptance is None or rel < acceptance else
                            'Likely manipulated' if risk >= threshold else 'Low detected manipulation risk')}
                for row,risk,rel in zip(parts['test'],calibrated['test'],reliability)]
    report['test_by_dataset'] = {dataset:detection_metrics(labels['test'][indices],calibrated['test'][indices],threshold)
        for dataset in sorted({r['dataset'] for r in parts['test']})
        if (indices := np.array([r['dataset']==dataset for r in parts['test']])).any()}
    report['localization_by_class'] = {label:{key:float(np.mean([r['localization'][key] for r in parts['test'] if r['label']==label and 'localization' in r]))
        for key in ('iou','dice')} for label in ('real','fake') if any(r['label']==label and 'localization' in r for r in parts['test'])}
    report['mean_test_probe_seconds'] = float(np.mean([r['elapsed_seconds'] for r in parts['test']]))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = evaluate(json.loads(args.features.read_text(encoding='utf-8')))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Saved {args.output}; application remains unvalidated.')
