"""Empirical group-resampling precision scenarios, not external power guarantees."""
import math
from statistics import NormalDist

import numpy as np

from research.journal_multiseed import paired_multiseed


def independent_class_reference(half_width=.05, confidence=.95):
    """Worst-case normal approximation, requiring independent Bernoulli units."""
    if not 0 < half_width < .5 or not 0 < confidence < 1:
        raise ValueError('Invalid precision/confidence')
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    return math.ceil(z * z * .25 / half_width ** 2)


def auc_group_kernel(labels, scores, group_indices, group_count):
    """Pairwise concordance sums, indexed by positive and negative groups.

    w.T @ kernel @ w / ((w @ positives) * (w @ negatives)) is exactly
    AUROC after repeating each whole group w times, including half-credit ties.
    """
    y = np.asarray(labels)
    score = np.asarray(scores, dtype=float)
    g = np.asarray(group_indices)
    if (y.ndim != 1 or score.shape != y.shape or g.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(score).all()
            or not np.issubdtype(g.dtype, np.integer) or group_count < 1
            or (g < 0).any() or (g >= group_count).any()):
        raise ValueError('Invalid labels, scores or group indices')
    y = y.astype(bool)
    p, n = np.flatnonzero(y), np.flatnonzero(~y)
    concordance = (score[p, None] > score[n]).astype(float)
    concordance += .5 * (score[p, None] == score[n])
    kernel = np.zeros((group_count, group_count))
    np.add.at(kernel, (g[p, None], g[n]), concordance)
    return kernel, np.bincount(g[p], minlength=group_count), np.bincount(g[n], minlength=group_count)


def precision_scenarios(records, condition, thresholds, group_counts,
                        draws=2000, seed=20261103, family_sizes=(1, 12, 18)):
    """Repeated hypothetical samples from the observed group distribution.

    Counts above observed groups are extrapolations, not newly observed groups.
    Widths describe a plug-in sampling distribution, not nested confidence
    interval coverage or an estimate of the external domain distribution.
    """
    if draws < 100 or not group_counts or any(int(n) != n or n < 2 for n in group_counts):
        raise ValueError('At least 100 draws and group counts >=2 required')
    if not family_sizes or any(int(n) != n or n < 1 for n in family_sizes):
        raise ValueError('Positive integer family sizes required')
    # Reuse the strict pairing/provenance and explicit-failure validation.
    checked = paired_multiseed(records, condition, thresholds, draws=1)
    tables = {(s, c): {} for s in thresholds for c in ('baseline', condition)}
    for row in records:
        key = (row['seed'], row['condition'])
        if key in tables:
            tables[key][row['sample_id']] = row
    common = sorted(i for i in next(iter(tables.values()))
                    if all(t[i]['logit'] is not None for t in tables.values()))
    ref = tables[(sorted(thresholds)[0], 'baseline')]
    group_ids = sorted({ref[i]['group_id'] for i in common})
    if len(group_ids) < 2 or {ref[i]['label'] for i in common} != {'real', 'fake'}:
        raise ValueError('Precision planning needs two scored classes and groups')
    group_index = {g: k for k, g in enumerate(group_ids)}
    g = np.array([group_index[ref[i]['group_id']] for i in common])
    y = np.array([ref[i]['label'] == 'fake' for i in common])
    differences = []
    for s in sorted(thresholds):
        kernels = [auc_group_kernel(y, [tables[(s, c)][i]['logit'] for i in common],
                                    g, len(group_ids)) for c in ('baseline', condition)]
        differences.append(kernels[1][0] - kernels[0][0])
    delta_kernel = np.mean(differences, axis=0)
    positive, negative = kernels[0][1:]
    result = []
    for count in group_counts:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(count)]))
        weights = rng.multinomial(int(count), np.full(len(group_ids), 1 / len(group_ids)), size=draws)
        denominators = (weights @ positive).astype(float) * (weights @ negative)
        valid = denominators > 0
        values = np.einsum('bi,ij,bj->b', weights[valid], delta_kernel, weights[valid], optimize=True) / denominators[valid]
        widths = {}
        for family in family_sizes:
            bounds = np.quantile(values, [.025 / family, 1 - .025 / family]).tolist() if valid.mean() >= .95 else None
            widths[str(family)] = {'central_bounds': bounds,
                                  'half_width': (bounds[1] - bounds[0]) / 2 if bounds else None}
        result.append({'sampled_group_draws': int(count), 'extrapolation': count > len(group_ids),
                       'valid_draws': int(valid.sum()), 'requested_draws': draws,
                       'expected_real_crops': float(count * negative.mean()),
                       'expected_fake_crops': float(count * positive.mean()),
                       'widths_by_family_size': widths})
    return {'condition': condition, 'observed_groups': len(group_ids),
            'observed_paired_images': len(common), 'paired_coverage': checked['paired_coverage'],
            'paired_class_coverage': checked['paired_class_coverage'],
            'observed_mean_delta': checked['mean_auroc_delta'],
            'seed_delta_sd': checked['seed_delta_sd'], 'seed': seed, 'scenarios': result,
            'interpretation': 'Empirical source-development plug-in widths; not external precision or coverage guarantees'}
