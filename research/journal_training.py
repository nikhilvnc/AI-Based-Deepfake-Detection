"""Source-only frozen-encoder experiment, separate from application models."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18, vit_b_16

from research.journal_evaluation import baseline_canvas, logit_metrics, select_source_threshold
from research.protocol import fingerprint

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {'resnet18_linear': 'resnet18-f37072fd.pth', 'vit_b16_linear': 'vit_b_16-c867db91.pth'}
WIDTHS = {'resnet18_linear': 512, 'vit_b16_linear': 768}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def source_fitting_rows(rows):
    """Never extract test/external features for fitting or model selection."""
    selected = [r for r in rows if r['split'] in {'train', 'dev', 'calibration'}]
    for split in ('train', 'dev', 'calibration'):
        if {r['label'] for r in selected if r['split'] == split} != {'real', 'fake'}:
            raise ValueError(f'{split} requires both classes')
    return selected


def load_encoder(model_id, expected_sha256):
    if model_id not in MODEL_FILES:
        raise ValueError('Unknown main-study encoder')
    weight = ROOT/'models/imagenet'/MODEL_FILES[model_id]
    if fingerprint(weight) != expected_sha256:
        raise ValueError('Encoder weight hash differs from frozen development run')
    model = resnet18(weights=None) if model_id == 'resnet18_linear' else vit_b_16(weights=None)
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
    if model_id == 'resnet18_linear':
        model.fc = nn.Identity()
    else:
        model.heads = nn.Identity()  # torchvision forward emits the final class token.
    return model.requires_grad_(False).eval()


def normalized_pixels(image):
    array = np.asarray(baseline_canvas(image), dtype=np.float32).copy() / 255.
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]


def validate_cache(cache, binding, rows, width, complete=False):
    if cache.get('binding') != binding:
        raise ValueError('Feature cache binding differs')
    values = cache['features']
    count = len(values)
    if values.ndim != 2 or values.shape[1] != width or count > len(rows):
        raise ValueError('Invalid feature cache shape')
    if complete and count != len(rows):
        raise ValueError('Incomplete final feature cache')
    if cache['sample_ids'] != [r['sha256'] for r in rows[:count]]:
        raise ValueError('Feature cache sample order differs')
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite cached features')


def extract_features(encoder, rows, output, binding, width, batch_size=16,
                     budget_seconds=21600, progress=lambda value: None):
    """Resumable CPU extraction; budgets include recorded prior extraction time."""
    if any(r['split'] not in {'train', 'dev', 'calibration'} for r in rows):
        raise ValueError('Only source-fitting splits may enter this extractor')
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix('.partial.pt')
    if output.exists():
        cache = torch.load(output, map_location='cpu', weights_only=True)
        validate_cache(cache, binding, rows, width, complete=True)
        return cache
    values = torch.empty((0, width)); prior = 0.; timing = {}
    if partial.exists():
        old = torch.load(partial, map_location='cpu', weights_only=True)
        validate_cache(old, binding, rows, width)
        values, prior, timing = old['features'], old['elapsed_seconds'], old.get('timing', {})
    started = time.perf_counter()
    def elapsed(): return prior + time.perf_counter() - started
    def save():
        cache = {'binding': binding, 'features': values, 'sample_ids': [r['sha256'] for r in rows[:len(values)]],
                 'elapsed_seconds': elapsed(), 'timing': timing}
        atomic_torch(partial, cache)
        return cache
    encoder.eval()
    for offset in range(len(values), len(rows), batch_size):
        if elapsed() >= budget_seconds:
            save()
            raise TimeoutError('Feature extraction budget reached; partial cache retained')
        batch = rows[offset:offset+batch_size]
        inputs = []
        for row in batch:
            content = Path(row['resolved_path']).read_bytes()
            if hashlib.sha256(content).hexdigest() != row['sha256']:
                raise ValueError('Input image changed after manifest validation')
            import io
            with Image.open(io.BytesIO(content)) as image:
                inputs.append(normalized_pixels(image))
        pixels = torch.stack(inputs)
        tick = time.perf_counter()
        with torch.inference_mode():
            features = encoder(pixels).detach().cpu()
        seconds = time.perf_counter() - tick
        if features.shape != (len(batch), width) or not torch.isfinite(features).all():
            raise ValueError('Encoder returned invalid features')
        if not timing:
            timing = {'first_batch_samples': len(batch), 'first_batch_forward_seconds': seconds,
                      'projected_forward_seconds': seconds / len(batch) * len(rows),
                      'note': 'Cold-batch feasibility estimate, not publication latency'}
        values = torch.cat((values, features))
        if len(values) % 256 == 0 or len(values) == len(rows):
            save()
            progress({'stage': 'extracting', 'processed': len(values), 'total': len(rows),
                      'elapsed_seconds': elapsed(), 'timing': timing})
    result = save(); partial.replace(output)
    return result


def fit_linear_head(features, labels, seed, learning_rate, epochs=30, batch_size=64, weight_decay=.01):
    if features.ndim != 2 or not len(features) or not torch.isfinite(features).all():
        raise ValueError('Finite 2D training features required')
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if labels.shape != (len(features),) or set(labels.tolist()) != {0., 1.}:
        raise ValueError('Both binary training classes are required')
    torch.manual_seed(seed)
    head = nn.Linear(features.shape[1], 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    counts = torch.bincount(labels.long(), minlength=2)
    sample_weights = len(labels) / (2 * counts[labels.long()].float())
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(features), generator=generator)
        total = 0.
        for offset in range(0, len(order), batch_size):
            idx = order[offset:offset+batch_size]
            logits = head(features[idx]).squeeze(1)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, labels[idx], reduction='none') * sample_weights[idx]).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(features))
    return head.eval(), losses


def head_logits(head, features):
    with torch.inference_mode():
        return head(features).squeeze(1).numpy().astype(float).tolist()


def fit_candidates(cache, rows, config, output, progress=lambda value: None):
    """Select LR only on development; use calibration only after selection."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    source_fitting_rows(rows)
    if any(r['split'] == 'test' for r in rows):
        raise ValueError('Test data must not enter head fitting')
    features = cache['features']
    if cache['sample_ids'] != [r['sha256'] for r in rows] or len(features) != len(rows):
        raise ValueError('Features and rows differ')
    y = torch.tensor([r['label'] == 'fake' for r in rows], dtype=torch.float32)
    ix = {split: torch.tensor([i for i, r in enumerate(rows) if r['split'] == split], dtype=torch.long)
          for split in ('train', 'dev', 'calibration')}
    fit_binding = {'cache_binding': cache['binding'], 'training': config,
                   'features_sha256': hashlib.sha256(features.numpy().tobytes()).hexdigest()}
    results = []
    for lr in config['learning_rates']:
        for seed in config['seeds']:
            path = output/f'head-lr{lr}-seed{seed}.pt'
            binding = dict(fit_binding, seed=seed, learning_rate=lr)
            if path.exists():
                old = torch.load(path, map_location='cpu', weights_only=True)
                if old['binding'] != binding: raise ValueError('Saved head binding differs')
                head = nn.Linear(features.shape[1], 1); head.load_state_dict(old['state_dict']); head.eval()
                losses = old['losses']
            else:
                head, losses = fit_linear_head(features[ix['train']], y[ix['train']], seed, lr,
                    config['head_epochs'], config['head_batch_size'], config['weight_decay'])
                atomic_torch(path, {'binding': binding, 'state_dict': head.state_dict(), 'losses': losses})
            logits = head_logits(head, features[ix['dev']])
            result = {'seed': seed, 'learning_rate': lr, 'checkpoint': path.name,
                      'checkpoint_sha256': fingerprint(path), 'development': logit_metrics(y[ix['dev']].tolist(), logits)}
            results.append(result)
            progress({'stage': 'fitting_head', 'completed': len(results), 'total': len(config['seeds'])*len(config['learning_rates'])})
    means = {lr: float(np.mean([r['development']['auroc'] for r in results if r['learning_rate'] == lr]))
             for lr in config['learning_rates']}
    selected_lr = max(config['learning_rates'], key=lambda lr: (means[lr], -lr))
    selected = []; predictions = []
    for result in results:
        if result['learning_rate'] != selected_lr: continue
        path = output/result['checkpoint']
        saved = torch.load(path, map_location='cpu', weights_only=True)
        head = nn.Linear(features.shape[1], 1); head.load_state_dict(saved['state_dict']); head.eval()
        calibration_logits = head_logits(head, features[ix['calibration']])
        threshold = select_source_threshold(y[ix['calibration']].tolist(), calibration_logits)
        selected.append(dict(result, threshold_logit=threshold,
                             threshold_source='baseline source calibration; not external evaluation'))
        for split in ('dev', 'calibration'):
            logits = head_logits(head, features[ix[split]])
            for i, logit in zip(ix[split].tolist(), logits):
                row = rows[i]
                predictions.append({k: row.get(k, '') for k in ('sha256', 'source_id', 'identity_id', 'group_id', 'label', 'split', 'dataset')} |
                                   {'seed': result['seed'], 'logit': logit, 'condition': 'baseline'})
    report = {'selection': 'mean baseline source-development raw-logit AUROC; LR ties choose smaller',
              'selected_learning_rate': selected_lr, 'candidate_mean_development_auroc': means,
              'candidates': results, 'selected': selected, 'binding': fit_binding,
              'test_or_external_predictions_used': False, 'validated_for_deployment': False}
    atomic_json(output/'selection.json', report)
    atomic_json(output/'source-predictions.json', predictions)
    return report
