"""Frozen-input, failure-aware final inference components, separate from the app."""
import csv
import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, UnidentifiedImageError
from torch import nn

from research.journal_evaluation import CONDITIONS, apply_condition, baseline_canvas, processing_environment
from research.journal_training import WIDTHS, load_encoder, normalized_pixels
from research.protocol import fingerprint

ROOT = Path(__file__).resolve().parents[1]


def environment():
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'numpy': np.__version__,
            'platform': platform.platform(), 'processing': processing_environment()}


def collect_inputs(root=ROOT):
    open_run = root / 'output/research/journal-open-holdout-v1-20261103'
    plan = json.loads((open_run / 'sample-plan.json').read_text())
    binding = json.loads((open_run / 'crop-binding.json').read_text())
    if fingerprint(open_run / 'sample-plan.json') != binding['sample_plan_sha256']:
        raise ValueError('Open-holdout plan changed')
    source_path = root / 'output/research/journal-evaluation-plan-20261103/reused-source-selection.csv'
    if fingerprint(source_path) != plan['source']['selected_manifest_sha256']:
        raise ValueError('Source selection changed')
    with source_path.open(newline='', encoding='utf-8') as f: source = list(csv.DictReader(f))
    external_path = Path(binding['fixed_crop_manifest'])
    if fingerprint(external_path) != binding['fixed_crop_manifest_sha256']:
        raise ValueError('Fixed crop manifest changed')
    external = json.loads(external_path.read_text())
    records = []
    for row in source:
        if row['split'] != 'test': raise ValueError('Wrong source evaluation split')
        records.append({'sample_id': 'source:' + row['sha256'], 'domain': 'OpenForensics-reused-source-test',
                        'label': row['label'], 'group_id': row['group_id'], 'asset_sha256': row['sha256'],
                        'crop_path': row['path'], 'crop_sha256': row['sha256'],
                        'crop_box': json.loads(row['crop_box']), 'preparation_error': None,
                        'baseline_path': row['path'], 'baseline_sha256': row['sha256']})
    for row in external:
        records.append({'sample_id': row['sample_id'], 'domain': row['domain'], 'label': row['label'],
                        'group_id': row['group_id'], 'asset_sha256': row['baseline_frame_sha256'],
                        'crop_path': row['crop_path'], 'crop_sha256': row['crop_sha256'],
                        'crop_box': row['crop_box'], 'preparation_error': row['error'],
                        'baseline_path': row['baseline_frame_path'], 'baseline_sha256': row['baseline_frame_sha256']})
    validate_inputs(records)
    if len(source) != 1106 or len(external) != 640: raise ValueError('Prospective counts changed')
    return sorted(records, key=lambda r: (r['domain'], r['group_id'], r['sample_id']))


def validate_inputs(records):
    ids = set(); crop_groups = {}; domains = {}
    for row in records:
        if row['sample_id'] in ids or row['label'] not in ('real', 'fake') or not row['group_id']:
            raise ValueError('Invalid/duplicate input metadata')
        ids.add(row['sample_id']); domains.setdefault(row['domain'], set()).add(row['label'])
        if row['preparation_error']:
            if row['crop_path'] is not None or row['crop_sha256'] is not None:
                raise ValueError('Preparation failure has a crop')
        else:
            if not row['crop_path'] or fingerprint(row['crop_path']) != row['crop_sha256']:
                raise ValueError('Frozen crop bytes differ')
            digest = row['crop_sha256']
            if digest in crop_groups and crop_groups[digest] != row['group_id']:
                raise ValueError('Duplicate crop crosses connected groups')
            crop_groups[digest] = row['group_id']
        if fingerprint(row['baseline_path']) != row['baseline_sha256']:
            raise ValueError('Frozen baseline bytes differ')
    if not domains or any(labels != {'real', 'fake'} for labels in domains.values()):
        raise ValueError('Every evaluation domain requires both classes')


def load_models(model_id, model_spec):
    encoder = load_encoder(model_id, model_spec['initial_weight_sha256'])
    heads = {}
    for item in model_spec['heads']:
        if fingerprint(item['path']) != item['checkpoint_sha256']: raise ValueError('Head changed')
        saved = torch.load(item['path'], map_location='cpu', weights_only=True)
        head = nn.Linear(WIDTHS[model_id], 1)
        head.load_state_dict(saved['state_dict']); heads[item['seed']] = head.requires_grad_(False).eval()
    return encoder, heads


def score_one(row, encoder, heads, model_id, freeze_sha256, conditions=CONDITIONS, condition_batch_size=12):
    if not isinstance(condition_batch_size, int) or condition_batch_size < 1:
        raise ValueError('Positive integer condition batch size required')
    values = {}; errors = {}; base_error = row['preparation_error']
    if not base_error:
        content = Path(row['crop_path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != row['crop_sha256']:
            raise ValueError('Image changed after freeze')
        try:
            with Image.open(io.BytesIO(content)) as image: canvas = baseline_canvas(image)
        except (OSError, UnidentifiedImageError) as exc:
            base_error = f'decode_failure:{type(exc).__name__}'
    if base_error:
        errors = {c: base_error for c in conditions}
    else:
        tensors = []; valid_conditions = []
        for condition in conditions:
            try:
                tensors.append(normalized_pixels(apply_condition(canvas, condition)))
                valid_conditions.append(condition)
            except OSError as exc:
                errors[condition] = f'processing_failure:{type(exc).__name__}'
        if tensors:
            with torch.inference_mode():
                features = torch.cat([encoder(torch.stack(tensors[start:start + condition_batch_size]))
                                      for start in range(0, len(tensors), condition_batch_size)])
                for seed, head in heads.items():
                    logits = head(features).squeeze(1).tolist()
                    if not np.isfinite(logits).all(): raise RuntimeError('Nonfinite model output; abort run')
                    values[seed] = dict(zip(valid_conditions, logits))
    output = []
    for seed in sorted(heads):
        for condition in conditions:
            output.append({k: row[k] for k in ('sample_id', 'domain', 'label', 'group_id', 'asset_sha256', 'crop_box', 'crop_sha256')} |
                          {'model_id': model_id, 'seed': seed, 'condition': condition,
                           'logit': None if condition in errors else values[seed][condition],
                           'error': errors.get(condition), 'freeze_sha256': freeze_sha256})
    return output


def validate_sample_output(payload, row, model, seeds, conditions, freeze_sha):
    if payload['freeze_sha256'] != freeze_sha or payload['sample_id'] != row['sample_id'] or payload['model_id'] != model:
        raise ValueError('Saved sample binding differs')
    expected = {(s, c) for s in seeds for c in conditions}; seen = set()
    for record in payload['records']:
        key = record['seed'], record['condition']
        if key in seen or key not in expected: raise ValueError('Unexpected/duplicate prediction')
        seen.add(key)
        if record['model_id'] != model or record['freeze_sha256'] != freeze_sha:
            raise ValueError('Prediction binding differs')
        if any(record[k] != row[k] for k in ('sample_id', 'domain', 'label', 'group_id', 'asset_sha256', 'crop_box', 'crop_sha256')):
            raise ValueError('Prediction lineage differs')
        if record['logit'] is None:
            if not record.get('error'): raise ValueError('Unexplained missing score')
        elif not np.isfinite(record['logit']) or record.get('error'):
            raise ValueError('Invalid score/error pair')
        if row['preparation_error'] and (record['logit'] is not None or record['error'] != row['preparation_error']):
            raise ValueError('Preparation failure was silently scored')
    if seen != expected: raise ValueError('Incomplete saved sample')
    if not np.isfinite(payload['elapsed_seconds_total']) or payload['elapsed_seconds_total'] < 0:
        raise ValueError('Invalid saved runtime')
