"""Verify final scoring against historical development predictions, never test data."""
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_final import load_models, score_one, validate_sample_output
from research.journal_evaluation import CONDITIONS
from research.journal_training import atomic_json
from research.protocol import fingerprint
from scripts.run_journal_development_matrix import verify_training


def verify():
    source = ROOT / 'output/research/journal-source-v1-20261103'
    pilot = ROOT / 'output/research/journal-development-matrix-20261103'
    destination = ROOT / 'output/research/journal-final-development-check-20261104'
    destination.mkdir(exist_ok=False)
    training, registry = verify_training(source)
    manifest = Path(training['manifest'])
    if fingerprint(manifest) != training['manifest_sha256']: raise ValueError('Source manifest changed')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows = {r['sha256']: r for r in csv.DictReader(f)}
    selected = json.loads((pilot / 'pilot-freeze.json').read_text())['samples'][:6]
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    output = {'role': 'source-development regression and feasibility check', 'scored_final_holdout': False,
              'passed': False, 'absolute_logit_tolerance': 1e-3, 'models': {},
              'code_sha256': {p: fingerprint(ROOT / p) for p in ('research/journal_final.py', 'scripts/verify_journal_final_development.py')}}
    for model, items in registry['models'].items():
        batch = 12 if model == 'resnet18_linear' else 1
        spec = {'initial_weight_sha256': training['weights'][model]['sha256'],
                'heads': [dict(r, path=str(source / model / 'heads' / r['checkpoint'])) for r in items]}
        encoder, heads = load_models(model, spec)
        old = {(r['sample_id'], r['seed'], r['condition']): r['logit'] for r in json.loads((pilot / f'{model}-predictions.json').read_text())}
        differences = []; durations = []; all_records = []
        for selected_row in selected:
            r = rows[selected_row['sha256']]
            if r['split'] != 'dev': raise ValueError('Only source development allowed')
            path = str((manifest.parent / r['path']).resolve())
            row = dict(sample_id=r['sha256'], label=r['label'], group_id=r['group_id'], domain='OpenForensics-development',
                       asset_sha256=r['sha256'], crop_path=path, crop_sha256=r['sha256'], crop_box=json.loads(r['crop_box']),
                       preparation_error=None, baseline_path=path, baseline_sha256=r['sha256'])
            tick = time.perf_counter()
            records = score_one(row, encoder, heads, model, 'development-only', condition_batch_size=batch)
            durations.append(time.perf_counter() - tick)
            validate_sample_output(dict(sample_id=row['sample_id'], model_id=model, freeze_sha256='development-only',
                records=records, elapsed_seconds_total=durations[-1]), row, model, sorted(heads), CONDITIONS, 'development-only')
            differences += [abs(r['logit'] - old[r['sample_id'], r['seed'], r['condition']]) for r in records]
            all_records.extend(records)
        maximum = max(differences)
        if maximum > output['absolute_logit_tolerance']: raise ValueError(f'Development scores differ: {model}: {maximum}')
        output['models'][model] = {'condition_batch_size': batch, 'images': len(selected), 'records': len(all_records),
            'maximum_absolute_logit_difference': maximum, 'seconds_per_image_all_conditions': durations,
            'median_seconds': float(np.median(durations)), 'max_seconds': max(durations)}
        atomic_json(destination / f'{model}-predictions.json', all_records)
        print(json.dumps({'model': model, **output['models'][model]}), flush=True)
        del encoder, heads; gc.collect()
    output['projection_seconds_1706_prepared_images'] = sum(r['median_seconds'] for r in output['models'].values()) * 1706
    output['projection_limitations'] = 'Six source-development images, not a warm-up-controlled benchmark or guaranteed runtime; loading, validation, disk writes and reporting excluded.'
    output['passed'] = True
    atomic_json(destination / 'report.json', output)


if __name__ == '__main__': verify()
