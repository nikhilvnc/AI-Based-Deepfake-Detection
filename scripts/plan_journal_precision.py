"""Plan sample precision from verified development predictions without inference."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_precision import independent_class_reference, precision_scenarios
from research.journal_training import atomic_json
from research.protocol import fingerprint


def plan(pilot, output):
    pilot, output = Path(pilot), Path(output)
    # Append-only: this planning run never overwrites a completed run.
    output.mkdir(parents=True, exist_ok=False)
    verification = json.loads((pilot / 'verification.json').read_text())
    if not verification['verified']:
        raise ValueError('A verified development pilot is required')
    freeze = json.loads((pilot / 'pilot-freeze.json').read_text())
    if any(r['split'] != 'dev' for r in freeze['samples']):
        raise ValueError('Planning input includes nondevelopment data')
    source = ROOT / 'output/research/journal-source-v1-20261103'
    if fingerprint(source / 'selected-models.json') != freeze['selected_registry_sha256']:
        raise ValueError('Selected registry changed')
    registry = json.loads((source / 'selected-models.json').read_text())
    source_freeze = json.loads((source / 'development-freeze.json').read_text())
    with Path(source_freeze['manifest']).open(newline='', encoding='utf-8') as f:
        manifest = list(csv.DictReader(f))
    if fingerprint(Path(source_freeze['manifest'])) != source_freeze['manifest_sha256']:
        raise ValueError('Audited source manifest changed')
    inventory = {}
    for split in sorted({r['split'] for r in manifest}):
        rows = [r for r in manifest if r['split'] == split]
        sizes = {}
        for row in rows: sizes[row['group_id']] = sizes.get(row['group_id'], 0) + 1
        inventory[split] = {'images': len(rows), 'known_source_groups': len(sizes),
                            'blank_identity_rows': sum(not r['identity_id'].strip() for r in rows),
                            'largest_group': max(sizes.values()),
                            'class_counts': {c: sum(r['label'] == c for r in rows) for c in ('real', 'fake')}}
    choices = {'group_counts': [32, 70, 128, 256, 512], 'draws': 2000, 'seed': 20261103,
               'family_sizes': [1, 12, 18], 'target_half_width': .05,
               'primary_conditions': ['jpeg_50', 'resize_50', 'blur_10']}
    atomic_json(output / 'planning-inputs.json', {'choices': choices,
        'pilot_verification_sha256': fingerprint(pilot / 'verification.json'),
        'code_sha256': {p: fingerprint(ROOT / p) for p in ('research/journal_precision.py', 'scripts/plan_journal_precision.py')},
        'python': platform.python_version(), 'numpy': np.__version__, 'final_holdout_execution_enabled': False})
    models = {}
    for model, items in registry['models'].items():
        path = pilot / f'{model}-predictions.json'
        if fingerprint(path) != verification['models'][model]['prediction_sha256']:
            raise ValueError('Verified predictions changed')
        records = json.loads(path.read_text())
        thresholds = {r['seed']: r['threshold_logit'] for r in items}
        models[model] = {c: precision_scenarios(records, c, thresholds, choices['group_counts'],
                             draws=choices['draws'], seed=choices['seed'], family_sizes=choices['family_sizes'])
                         for c in choices['primary_conditions']}
    result = {'status': 'development_precision_scenarios_completed', 'choices': choices,
              'independent_bernoulli_reference_per_class': independent_class_reference(),
              'source_inventory': inventory, 'models': models,
              'final_sample_count_selected': False, 'final_holdout_execution_enabled': False}
    atomic_json(output / 'precision.json', result)
    lines = ['# Development-based precision scenarios', '',
             'Plug-in resampling of only 32 observed source-development groups. Larger group counts are hypothetical extrapolations; they do not add independent evidence or predict external precision.', '',
             '| Configuration | Contrast | Group draws | Pointwise half-width | Family 12 half-width | Family 18 half-width |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for model, conditions in models.items():
        for condition, measurement in conditions.items():
            for row in measurement['scenarios']:
                values = [row['widths_by_family_size'][str(n)]['half_width'] for n in choices['family_sizes']]
                formatted = ['suppressed' if x is None else f'{x:.4f}' for x in values]
                lines.append(f"| {model} | {condition} | {row['sampled_group_draws']} | {' | '.join(formatted)} |")
    lines += ['', '385 per class is an independent Bernoulli normal-approximation reference, not a requirement of 385 correlated crops.',
              'No final sample size is selected by these widths. Candidate inventory, known identity/source components, access and resource feasibility must be resolved first.', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'output': str(output), 'status': result['status'], 'source_inventory': inventory}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=ROOT / 'output/research/journal-development-matrix-20261103')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/research/journal-precision-20261103')
    args = parser.parse_args()
    plan(args.pilot, args.output)
