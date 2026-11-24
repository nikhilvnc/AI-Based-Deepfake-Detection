"""Freeze or execute the bounded journal matrix; final results never tune models."""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_evaluation import CONDITIONS, logit_metrics
from research.journal_final import collect_inputs, environment, load_models, score_one, validate_inputs, validate_sample_output
from research.journal_final_statistics import joint_condition_cohort, cross_domain_contrast, baseline_group_intervals
from research.journal_multiseed import paired_multiseed
from research.journal_training import atomic_json, digest_json
from research.protocol import fingerprint
from scripts.run_journal_development_matrix import verify_training

CODE = ['scripts/run_journal_final.py', 'research/journal_final.py', 'research/journal_final_statistics.py',
        'research/journal_evaluation.py', 'research/journal_multiseed.py', 'research/journal_training.py',
        'research/protocol.py', 'scripts/run_journal_development_matrix.py', 'scripts/benchmark_journal_cpu.py',
        'scripts/audit_journal_cross_dataset.py', 'research/journal_precision.py', 'scripts/verify_journal_final_development.py']


def create_freeze(run):
    source_run = ROOT / 'output/research/journal-source-v1-20261103'
    training, registry = verify_training(source_run)
    audit_dir = ROOT / 'output/research/journal-cross-dataset-audit-20261103'
    audit = json.loads((audit_dir / 'report.json').read_text())
    if audit['status'] != 'no_candidates_at_predeclared_threshold':
        raise ValueError('Duplicate candidates need a separate documented review before freezing')
    if fingerprint(audit_dir / 'screening-specification.json') != audit['specification_sha256'] or fingerprint(audit_dir / 'signatures.json') != audit['signatures_sha256']:
        raise ValueError('Duplicate screening artifacts changed')
    timing_dir = ROOT / 'output/research/journal-cpu-20261103'
    if not json.loads((timing_dir / 'status.json').read_text())['complete']: raise ValueError('Timing is incomplete')
    timing = json.loads((timing_dir / 'timing-plan.json').read_text())
    if timing['code_sha256'] != fingerprint(ROOT / 'scripts/benchmark_journal_cpu.py'):
        raise ValueError('Timing code changed')
    if timing['selected_registry_sha256'] != fingerprint(source_run / 'selected-models.json'):
        raise ValueError('Timing used different selected models')
    current = environment()
    if any(timing[k] != current[k] for k in ('python', 'torch', 'torchvision', 'numpy')):
        raise ValueError('Timing and inference environments differ')
    inputs = collect_inputs()
    smoke_path = ROOT / 'output/research/journal-final-development-check-20261104/report.json'
    smoke = json.loads(smoke_path.read_text())
    if not smoke['passed'] or smoke['scored_final_holdout']:
        raise ValueError('Development-only verification required')
    for filename, digest in smoke['code_sha256'].items():
        if fingerprint(ROOT / filename) != digest: raise ValueError('Development-verified code changed')
    models = {}
    for model, heads in registry['models'].items():
        models[model] = {'initial_weight_sha256': training['weights'][model]['sha256'],
                         'condition_batch_size': smoke['models'][model]['condition_batch_size'],
                         'heads': [dict(item, path=str(source_run / model / 'heads' / item['checkpoint'])) for item in heads]}
    paths = [smoke_path, source_run / 'development-freeze.json', source_run / 'selected-models.json',
             audit_dir / 'report.json', audit_dir / 'screening-specification.json',
             timing_dir / 'timing-plan.json', timing_dir / 'results.json', timing_dir / 'status.json']
    for directory, names in [
        ('output/research/journal-open-holdout-v1-20261103', ['sample-plan.json', 'crop-binding.json', 'verification.json', 'crop-verification.json']),
        ('data/research/deepfaketimit/fixed-crops-v1', ['manifest.json', 'report.json', 'crop-preparation-freeze.json']),
        ('output/research/journal-evaluation-plan-20261103', ['sample-plan.json', 'reused-source-selection.csv']),
        ('output/research/journal-precision-20261103', ['precision.json']),
        ('research/configs', ['journal_protocol_v1.json', 'journal_open_holdout_preparation_v1.json'])]:
        paths += [ROOT / directory / name for name in names]
    plan = {'status': 'frozen_before_fresh_holdout_classifier_inference', 'date': '2026-11-04',
            'models': models, 'inputs': inputs, 'environment': current, 'hardware': timing['hardware'],
            'code_sha256': {p: fingerprint(ROOT / p) for p in CODE},
            'artifacts_sha256': {str(p): fingerprint(p) for p in paths},
            'conditions': list(CONDITIONS), 'primary_conditions': ['jpeg_50', 'resize_50', 'blur_10'],
            'primary_family_size': 12, 'bootstrap_draws': 2000, 'bootstrap_seed': 20261103,
            'paired_cohort': 'common successful samples across all 12 conditions and selected seeds within each model/domain',
            'baseline_intervals': 'pointwise connected-group AUROC/balanced-accuracy/fake-recall/FPR estimates on the joint cohort; not additional primary tests',
            'cross_domain_contrasts': 'exploratory pointwise intervals; independently sampled domains unless known groups overlap',
            'threads': {'intraop': 4, 'interop': 1}, 'dtype': 'float32', 'device': 'cpu',
            'batch': 'fixed per configuration from source-development timing: ResNet18 12, ViT 1; encoder shared across three heads',
            'inference_budget_seconds_total': 7200, 'report_budget_bytes': 1000000000,
            'stopping_rule': 'complete every frozen eligible row or label run incomplete; no result-based extension',
            'failures': 'explicit preparation/decode/processing failures; hash changes, model errors and nonfinite outputs abort the run',
            'source_role': 'previously inspected reused source evaluation',
            'external_role': 'fresh to this project classifier evaluation; older controlled dataset with only 16 known subject-pair groups',
            'unknown_identity_and_pretraining_overlap': True, 'validated_for_deployment': False,
            'final_holdout_execution_enabled': True}
    run.mkdir(parents=True, exist_ok=False)
    atomic_json(run / 'final-freeze.json', plan)
    atomic_json(run / 'status.json', {'stage': 'frozen_not_started', 'complete': False, 'elapsed_seconds_total': 0.,
                                    'freeze_sha256': digest_json(plan), 'eligible_images': len(inputs)})
    print(json.dumps({'stage': 'frozen_not_started', 'images': len(inputs), 'freeze_sha256': digest_json(plan)}))


def validate_freeze(plan):
    if plan['status'] != 'frozen_before_fresh_holdout_classifier_inference' or not plan['final_holdout_execution_enabled']:
        raise ValueError('Final protocol is not frozen/enabled')
    if environment() != plan['environment']: raise ValueError('Execution environment changed')
    for filename, digest in plan['code_sha256'].items():
        if fingerprint(ROOT / filename) != digest: raise ValueError(f'Frozen code changed: {filename}')
    for filename, digest in plan['artifacts_sha256'].items():
        if fingerprint(filename) != digest: raise ValueError(f'Frozen artifact changed: {filename}')
    validate_inputs(plan['inputs'])


def output_path(run, model, sample_id):
    return run / 'predictions' / model / (hashlib.sha256(sample_id.encode()).hexdigest() + '.json')


def read_saved(run, plan, freeze_sha):
    saved = {}; elapsed = 0.
    for model, spec in plan['models'].items():
        seeds = [r['seed'] for r in spec['heads']]
        expected_paths = {output_path(run, model, row['sample_id']) for row in plan['inputs']}
        folder = run / 'predictions' / model
        if folder.exists() and any(p not in expected_paths for p in folder.glob('*.json')):
            raise ValueError('Unexpected saved sample files')
        for row in plan['inputs']:
            path = output_path(run, model, row['sample_id'])
            if path.exists():
                payload = json.loads(path.read_text())
                validate_sample_output(payload, row, model, seeds, plan['conditions'], freeze_sha)
                saved[(model, row['sample_id'])] = payload
                elapsed = max(elapsed, payload['elapsed_seconds_total'])
    return saved, elapsed


def report_results(run, plan, saved):
    results = {}; cohorts = {}; means = {}; domains = sorted({r['domain'] for r in plan['inputs']})
    for model, spec in plan['models'].items():
        thresholds = {r['seed']: r['threshold_logit'] for r in spec['heads']}
        records = [r for (m, _), payload in saved.items() if m == model for r in payload['records']]
        results[model] = {}; cohorts[model] = {}; means[model] = {}
        for domain in domains:
            part = [r for r in records if r['domain'] == domain]
            cohort = joint_condition_cohort(part, plan['conditions'], sorted(thresholds)); cohorts[model][domain] = cohort
            absolute = {}
            for condition in plan['conditions']:
                absolute[condition] = {}
                for seed, threshold in thresholds.items():
                    selected = [r for r in part if r['condition'] == condition and r['seed'] == seed]
                    absolute[condition][str(seed)] = logit_metrics([r['label'] == 'fake' for r in selected], [r['logit'] for r in selected], threshold)
            paired = {c: paired_multiseed(cohort, c, thresholds, draws=plan['bootstrap_draws'],
                                           seed=plan['bootstrap_seed'], family_size=plan['primary_family_size']) for c in plan['primary_conditions']}
            from collections import Counter
            failures = {c: {str(s): dict(Counter(r['error'] for r in part if r['condition'] == c and r['seed'] == s and r['logit'] is None))
                            for s in thresholds} for c in plan['conditions']}
            results[model][domain] = {'absolute_available_case_metrics': absolute, 'primary_joint_cohort_paired': paired,
                'failure_reasons_by_condition_seed': failures,
                'baseline_joint_cohort_intervals': baseline_group_intervals(cohort, thresholds, plan['bootstrap_draws'], plan['bootstrap_seed'])}
            means[model][domain] = {}
            for c, values in absolute.items():
                means[model][domain][c] = {k: float(np.mean([v[k] for v in values.values()]))
                    if all(v[k] is not None for v in values.values()) else None
                    for k in ('auroc', 'balanced_accuracy', 'fake_recall', 'fpr', 'average_precision', 'coverage')}
    contrasts = {}
    source, external = 'OpenForensics-reused-source-test', 'DeepfakeTIMIT-HQ-with-VidTIMIT-real'
    for model, spec in plan['models'].items():
        thresholds = {r['seed']: r['threshold_logit'] for r in spec['heads']}
        contrasts[model] = {c: cross_domain_contrast(cohorts[model][source], cohorts[model][external], c, thresholds,
                                                     draws=plan['bootstrap_draws'], seed=plan['bootstrap_seed']) for c in plan['primary_conditions']}
    names = sorted(plan['models'])
    baseline_differences = {d: {'comparison': f'{names[1]} minus {names[0]}',
        'mean_raw_logit_auroc_difference': means[names[1]][d]['baseline']['auroc'] - means[names[0]][d]['baseline']['auroc']
        if means[names[1]][d]['baseline']['auroc'] is not None and means[names[0]][d]['baseline']['auroc'] is not None else None,
        'interpretation': 'descriptive detector-configuration difference, not causal architecture attribution'} for d in domains}
    atomic_json(run / 'metrics.json', {'freeze_sha256': digest_json(plan), 'models': results, 'means_across_fitted_seeds': means,
        'baseline_configuration_differences': baseline_differences, 'exploratory_cross_domain_contrasts': contrasts})
    lines = ['# Frozen journal matrix results', '', 'Raw-logit AUROC; thresholds fixed on source calibration. Means across fitted heads are not an ensemble.', '',
             '| Configuration | Domain | Condition | AUROC | Balanced accuracy | Fake recall | FPR | Coverage |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for model in names:
        for domain in domains:
            for condition, values in means[model][domain].items():
                numbers = ['undefined' if values[k] is None else f'{values[k]:.4f}' for k in ('auroc', 'balanced_accuracy', 'fake_recall', 'fpr', 'coverage')]
                lines.append(f"| {model} | {domain} | {condition} | {' | '.join(numbers)} |")
    lines += ['', 'Per-seed AP/prevalence, confusion matrices, failures, joint-cohort paired intervals and separate seed variability are in metrics.json.',
              'The source test was historically inspected. The external dataset has only 16 known subject-pair groups and uses original-guided fixed crops.',
              'Cross-domain contrasts are descriptive. Unknown identity/pretraining overlap and different encoding/crop histories remain limitations.',
              'No model or threshold is changed or deployed from these results.', '']
    (run / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def execute(run):
    plan = json.loads((run / 'final-freeze.json').read_text()); freeze_sha = digest_json(plan)
    previous = json.loads((run / 'status.json').read_text())
    if previous['stage'] == 'completed':
        raise ValueError('Completed final run is preserved; use report artifacts')
    lock = run / 'run.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    started = time.perf_counter(); prior = 0.; saved = {}
    def elapsed(): return prior + time.perf_counter() - started
    def status(stage, **fields):
        value = {'stage': stage, 'complete': stage == 'completed', 'freeze_sha256': freeze_sha,
                 'elapsed_seconds_total': elapsed(), 'completed_model_images': len(saved), **fields}
        atomic_json(run / 'status.json', value); print(json.dumps(value), flush=True)
    try:
        old = json.loads((run / 'status.json').read_text())
        if old['freeze_sha256'] != freeze_sha: raise ValueError('Status binding changed')
        prior = old['elapsed_seconds_total']
        validate_freeze(plan)
        saved, saved_time = read_saved(run, plan, freeze_sha); prior = max(prior, saved_time)
        torch.set_num_threads(plan['threads']['intraop']); torch.set_num_interop_threads(plan['threads']['interop'])
        torch.use_deterministic_algorithms(True)
        total = len(plan['inputs']) * len(plan['models'])
        for model, spec in plan['models'].items():
            pending = [r for r in plan['inputs'] if (model, r['sample_id']) not in saved]
            if not pending: continue
            if elapsed() >= plan['inference_budget_seconds_total']: raise TimeoutError('Cumulative inference cap reached')
            encoder, heads = load_models(model, spec)
            folder = run / 'predictions' / model; folder.mkdir(parents=True, exist_ok=True)
            for row in pending:
                if elapsed() >= plan['inference_budget_seconds_total']: raise TimeoutError('Cumulative inference cap reached')
                records = score_one(row, encoder, heads, model, freeze_sha, plan['conditions'], spec['condition_batch_size'])
                payload = {'freeze_sha256': freeze_sha, 'sample_id': row['sample_id'], 'model_id': model,
                           'elapsed_seconds_total': elapsed(), 'records': records}
                validate_sample_output(payload, row, model, sorted(heads), plan['conditions'], freeze_sha)
                atomic_json(output_path(run, model, row['sample_id']), payload); saved[(model, row['sample_id'])] = payload
                if len(saved) % 25 == 0 or len(saved) == total:
                    status('scoring', model=model, total_model_images=total)
                    used = sum(p.stat().st_size for p in run.rglob('*') if p.is_file())
                    if used > plan['report_budget_bytes']: raise RuntimeError('Prediction/report storage cap reached')
            del encoder, heads; gc.collect()
        if len(saved) != total: raise ValueError('Incomplete matrix')
        if elapsed() > plan['inference_budget_seconds_total']:
            raise TimeoutError('Inference completed beyond cumulative cap; requires a documented deviation, not an automatic extension')
        status('summarizing', inference_elapsed_seconds=elapsed())
        report_results(run, plan, saved)
        status('completed', total_prediction_records=total * len(plan['conditions']) * len(next(iter(plan['models'].values()))['heads']))
    except Exception as exc:
        status('incomplete', error=f'{type(exc).__name__}: {exc}'); raise
    finally: lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--freeze', action='store_true'); modes.add_argument('--execute', action='store_true')
    parser.add_argument('--run', type=Path, default=ROOT / 'output/research/journal-final-v1-20261104')
    args = parser.parse_args()
    create_freeze(args.run) if args.freeze else execute(args.run)
