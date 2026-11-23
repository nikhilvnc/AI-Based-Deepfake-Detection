"""Deterministic still-crop degradations and logit-based journal measurements.

Independent of app inference and historical experiment code. These helpers do
not authorize/freeze a run or turn synthetic test fixtures into study evidence.
"""
import io

import numpy as np
from PIL import Image, ImageFilter, features


PROCESSING_VERSION = 'fixed-crop-224-pillow-v1'
CONDITIONS = (
    'baseline', 'jpeg_90', 'jpeg_70', 'jpeg_50', 'jpeg_30',
    'resize_75', 'resize_50', 'resize_25',
    'blur_05', 'blur_10', 'blur_20', 'resize_50_jpeg_50',
)


def processing_environment():
    return {'version': PROCESSING_VERSION, 'pillow': Image.__version__,
            'jpeg_codec': features.version_codec('jpg'),
            'jpeg_turbo': features.check_feature('libjpeg_turbo')}


def baseline_canvas(crop):
    """Input must already be the fixed, orientation-corrected facial crop."""
    return crop.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)


def _jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality, subsampling=2,
               optimize=False, progressive=False)
    with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
        return decoded.convert('RGB')


def _resize(image, side):
    return image.resize((side, side), Image.Resampling.BILINEAR).resize(
        (224, 224), Image.Resampling.BILINEAR)


def apply_condition(canvas, condition):
    """Always pass the same baseline canvas; no hidden cumulative transforms."""
    if canvas.mode != 'RGB' or canvas.size != (224, 224):
        raise ValueError('A fixed RGB 224 x 224 baseline canvas is required')
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown processing condition: {condition}')
    if condition == 'baseline':
        return canvas.copy()
    if condition.startswith('jpeg_'):
        return _jpeg(canvas, int(condition.split('_')[1]))
    if condition == 'resize_50_jpeg_50':
        return _jpeg(_resize(canvas, 112), 50)
    if condition.startswith('resize_'):
        return _resize(canvas, {'resize_75': 168, 'resize_50': 112, 'resize_25': 56}[condition])
    return canvas.filter(ImageFilter.GaussianBlur(
        {'blur_05': .5, 'blur_10': 1., 'blur_20': 2.}[condition]))


def _arrays(labels, logits):
    y = np.asarray(labels)
    values = list(logits)
    if y.ndim != 1 or len(y) != len(values) or not np.isin(y, [0, 1]).all():
        raise ValueError('Equal-length binary labels and scalar logits are required')
    present = np.array([v is not None for v in values], dtype=bool)
    scores = np.array([float(v) if v is not None else np.nan for v in values])
    if scores.ndim != 1 or not np.isfinite(scores[present]).all():
        raise ValueError('Logits must be finite; use explicit None for a failed prediction')
    return y.astype(bool), scores, present


def _auc(y, scores):
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    ends = np.r_[starts[1:], len(scores)]
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _average_precision(y, scores):
    if not y.any():
        return None
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    tp = np.cumsum(sorted_labels)[ends]
    recalls = tp / y.sum()
    precisions = tp / (ends + 1)
    return float(np.sum(np.diff(np.r_[0., recalls]) * precisions))


def logit_metrics(labels, logits, threshold=0.):
    """Ranking uses unmodified logits; no Brier/ECE on non-probability scores."""
    if not np.isfinite(threshold):
        raise ValueError('Threshold must be a finite logit')
    all_y, all_scores, present = _arrays(labels, logits)
    y, scores = all_y[present], all_scores[present]
    predicted = scores >= threshold
    tp, fp = int((predicted & y).sum()), int((predicted & ~y).sum())
    fn, tn = int((~predicted & y).sum()), int((~predicted & ~y).sum())
    fake_recall = tp / (tp + fn) if tp + fn else None
    real_recall = tn / (tn + fp) if tn + fp else None
    return {
        'total': len(all_y), 'scored': len(y), 'failed': int((~present).sum()),
        'coverage': len(y) / len(all_y) if len(all_y) else 0.,
        'class_coverage': {
            label: float(present[all_y == value].mean()) if (all_y == value).any() else None
            for label, value in [('real', False), ('fake', True)]},
        'failed_by_class': {'real': int((~present & ~all_y).sum()), 'fake': int((~present & all_y).sum())},
        'eligible_fake_prevalence': float(all_y.mean()) if len(all_y) else None,
        'scored_fake_prevalence': float(y.mean()) if len(y) else None,
        'auroc': _auc(y, scores), 'average_precision': _average_precision(y, scores),
        'balanced_accuracy': (fake_recall + real_recall) / 2 if fake_recall is not None and real_recall is not None else None,
        'fake_recall': fake_recall, 'real_recall': real_recall,
        'fpr': fp / (fp + tn) if fp + tn else None,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'threshold_logit': float(threshold), 'ranking_input': 'raw_logit',
    }


def select_source_threshold(labels, logits):
    """Caller must pass source-calibration baseline ONLY; freeze the result."""
    y, scores, present = _arrays(labels, logits)
    y, scores = y[present], scores[present]
    if not y.any() or y.all():
        raise ValueError('Threshold selection needs scored examples of both classes')
    above_maximum = np.nextafter(scores.max(), np.inf)
    if not np.isfinite(above_maximum):
        raise ValueError('Logits too extreme to represent an all-real threshold')
    candidates = np.r_[np.unique(scores), above_maximum]
    real, fake = np.sort(scores[~y]), np.sort(scores[y])
    real_recall = np.searchsorted(real, candidates, side='left') / len(real)
    fake_recall = 1 - np.searchsorted(fake, candidates, side='left') / len(fake)
    index = max(range(len(candidates)), key=lambda i: (
        float((real_recall[i] + fake_recall[i]) / 2), float(real_recall[i]),
        -abs(float(candidates[i])), float(candidates[i])))
    return float(candidates[index])


def paired_condition_analysis(records, condition, threshold, draws=2000, seed=20261103,
                              alpha=.05):
    """One model/seed/domain: match samples, then bootstrap paired source groups.

    Supply group_id from connected source/identity components, not crop IDs.
    All eligible samples need an explicit row for both conditions; a failed row
    has logit=None and a nonempty error. Other processing conditions are ignored.
    """
    if condition == 'baseline' or condition not in CONDITIONS:
        raise ValueError('Choose a nonbaseline protocol condition')
    if not isinstance(draws, int) or draws < 1 or not 0 < alpha < 1:
        raise ValueError('Positive integer draws and alpha in (0,1) required')
    tables = {'baseline': {}, condition: {}}
    contexts = {key: set() for key in ('model_id', 'seed', 'domain')}
    for row in records:
        if row['condition'] not in tables:
            continue
        for key in contexts:
            contexts[key].add(row.get(key))
        key = row['sample_id']
        if not isinstance(key, str) or not key or not isinstance(row['group_id'], str) or not row['group_id']:
            raise ValueError('Nonempty string sample_id and connected group_id required')
        if row['label'] not in ('real', 'fake'):
            raise ValueError('Labels must be real/fake')
        if row['logit'] is None and not row.get('error'):
            raise ValueError('A failed prediction needs an explicit error')
        if key in tables[row['condition']]:
            raise ValueError('Duplicate sample/condition prediction')
        tables[row['condition']][key] = row
    if any(len(values) > 1 for values in contexts.values()):
        raise ValueError('Analyze one model, seed and domain at a time')
    if not tables['baseline'] or tables['baseline'].keys() != tables[condition].keys():
        raise ValueError('Both conditions require the same explicit sample records')
    ids = sorted(tables['baseline'])
    base = [tables['baseline'][key] for key in ids]
    changed = [tables[condition][key] for key in ids]
    for a, b in zip(base, changed):
        if (a['label'], a['group_id']) != (b['label'], b['group_id']):
            raise ValueError('Paired sample label/group metadata differs')
    labels = [r['label'] == 'fake' for r in base]
    y, a, pa = _arrays(labels, [r['logit'] for r in base])
    _, b, pb = _arrays(labels, [r['logit'] for r in changed])
    common = pa & pb
    available = {name: logit_metrics(labels, [r['logit'] for r in rows], threshold)
                 for name, rows in [('baseline', base), (condition, changed)]}
    am, bm = logit_metrics(y[common], a[common], threshold), logit_metrics(y[common], b[common], threshold)
    metrics = ('auroc', 'average_precision', 'balanced_accuracy', 'fake_recall', 'fpr')
    deltas = {key: bm[key] - am[key] if bm[key] is not None and am[key] is not None else None for key in metrics}
    groups = np.array([r['group_id'] for r in base])[common]
    unique = np.unique(groups)
    bootstrap = []
    if len(unique) >= 2 and deltas['auroc'] is not None:
        rng = np.random.default_rng(seed)
        clusters = [np.flatnonzero(groups == g) for g in unique]
        paired_y, paired_a, paired_b = y[common], a[common], b[common]
        for _ in range(draws):
            indices = np.concatenate([clusters[i] for i in rng.integers(0, len(unique), len(unique))])
            first, second = _auc(paired_y[indices], paired_a[indices]), _auc(paired_y[indices], paired_b[indices])
            if first is not None and second is not None:
                bootstrap.append(second - first)
    valid_fraction = len(bootstrap) / draws
    interval = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2]).tolist() if valid_fraction >= .95 else None
    return {'condition': condition, 'available_case_metrics': available,
            'paired_metrics': {'baseline': am, condition: bm}, 'paired_deltas': deltas,
            'paired_total': int(common.sum()), 'paired_coverage': float(common.mean()),
            'paired_class_coverage': {label: float(common[y == value].mean()) if (y == value).any() else None
                                      for label, value in [('real', False), ('fake', True)]},
            'paired_groups': len(unique), 'bootstrap_draws': draws, 'bootstrap_seed': seed,
            'bootstrap_valid_draws': len(bootstrap), 'bootstrap_invalid_draws': draws - len(bootstrap),
            'auroc_delta_interval': interval, 'interval_alpha': alpha,
            'interval_scope': 'connected-group uncertainty conditional on one fitted seed; not training uncertainty'}
