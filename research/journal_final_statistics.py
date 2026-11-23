"""Joint-condition cohorts and descriptive cross-domain paired AUROC contrasts."""
import numpy as np

from research.journal_evaluation import _auc
from research.journal_multiseed import paired_multiseed
from research.journal_precision import auc_group_kernel


def baseline_group_intervals(records, thresholds, draws=2000, seed=20261103):
    """Pointwise baseline estimation on the joint cohort, conditional on fitted heads."""
    from research.journal_evaluation import logit_metrics
    seeds = sorted(thresholds)
    tables = {s: {r['sample_id']: r for r in records if r['condition'] == 'baseline' and r['seed'] == s} for s in seeds}
    ids = sorted(i for i in tables[seeds[0]] if all(t[i]['logit'] is not None for t in tables.values()))
    reference = tables[seeds[0]]
    y = np.array([reference[i]['label'] == 'fake' for i in ids], dtype=bool)
    groups = sorted({reference[i]['group_id'] for i in ids})
    group_index = {g: k for k, g in enumerate(groups)}
    indices = np.array([group_index[reference[i]['group_id']] for i in ids], dtype=int)
    keys = ('auroc', 'balanced_accuracy', 'fake_recall', 'fpr')
    scores = [np.array([tables[s][i]['logit'] for i in ids]) for s in seeds]
    metrics = [logit_metrics(y, values, thresholds[s]) for s, values in zip(seeds, scores)]
    output = {'paired_images': len(ids), 'paired_groups': len(groups), 'per_seed': dict(zip(seeds, metrics)),
              'intervals': {k: None for k in keys}, 'valid_draws': 0, 'requested_draws': draws,
              'interpretation': 'Pointwise baseline estimation on all-condition/all-seed complete cases; conditional on fitted heads.'}
    if len(groups) < 2 or not y.any() or y.all(): return output
    kernels = [auc_group_kernel(y, values, indices, len(groups)) for values in scores]
    kernel = np.mean([r[0] for r in kernels], axis=0); positive, negative = kernels[0][1:]
    tp = []; fp = []
    for s, values in zip(seeds, scores):
        predicted = values >= thresholds[s]
        tp.append(np.bincount(indices[y & predicted], minlength=len(groups)))
        fp.append(np.bincount(indices[(~y) & predicted], minlength=len(groups)))
    weights = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    p, n = weights @ positive, weights @ negative
    valid = (p > 0) & (n > 0); weights = weights[valid]; p, n = p[valid], n[valid]
    recall = weights @ np.mean(tp, axis=0) / p; fpr = weights @ np.mean(fp, axis=0) / n
    distributions = {'auroc': np.einsum('bi,ij,bj->b', weights, kernel, weights, optimize=True) / (p * n),
                     'fake_recall': recall, 'fpr': fpr, 'balanced_accuracy': (recall + 1 - fpr) / 2}
    output['valid_draws'] = int(valid.sum())
    if valid.mean() >= .95:
        output['intervals'] = {k: np.quantile(v, [.025, .975]).tolist() for k, v in distributions.items()}
    output['seed_standard_deviation'] = {k: float(np.std([m[k] for m in metrics], ddof=1)) if len(seeds) > 1 else None for k in keys}
    return output


def joint_condition_cohort(records, conditions, seeds):
    """Keep a common sample cohort across all conditions/seeds, preserving failures."""
    tables = {}; metadata = {}; contexts = set()
    expected = {(c, s) for c in conditions for s in seeds}
    for row in records:
        key = (row['condition'], row['seed'])
        if key not in expected: raise ValueError('Unexpected condition/seed')
        contexts.add((row['model_id'], row['domain']))
        sample = row['sample_id']
        meta = tuple(row[k] for k in ('label', 'group_id', 'asset_sha256'))
        if sample in metadata and metadata[sample] != meta: raise ValueError('Inconsistent sample metadata')
        metadata[sample] = meta
        table = tables.setdefault(sample, {})
        if key in table: raise ValueError('Duplicate prediction')
        if row['logit'] is None and not row.get('error'): raise ValueError('Unexplained failure')
        if row['logit'] is not None and not np.isfinite(row['logit']): raise ValueError('Nonfinite score')
        table[key] = row
    if len(contexts) != 1 or not tables or any(set(t) != expected for t in tables.values()):
        raise ValueError('Complete explicit prediction grid for one model/domain required')
    incomplete = {sample for sample, table in tables.items() if any(r['logit'] is None for r in table.values())}
    return [dict(row, logit=None, error='not_in_all_conditions_all_seeds_complete_cohort')
            if row['sample_id'] in incomplete else dict(row) for row in records]


def cross_domain_contrast(source, external, condition, thresholds, draws=2000, seed=20261103):
    """External-minus-source degradation delta; shared groups resampled jointly.

    Independently resample domains only when no known group ID overlaps. Unknown
    identity overlap is disclosed, never inferred away from different namespaces.
    """
    if draws < 1: raise ValueError('Positive draws required')
    checks = [paired_multiseed(r, condition, thresholds, draws=1) for r in (source, external)]
    seeds = sorted(thresholds)
    models = {r['model_id'] for r in source + external}
    domains = [{r['domain'] for r in records} for records in (source, external)]
    if len(models) != 1 or any(len(d) != 1 for d in domains) or domains[0] == domains[1]:
        raise ValueError('One model and two distinct domains required')
    arrays = []
    for records in (source, external):
        tables = {(s, c): {} for s in seeds for c in ('baseline', condition)}
        for row in records:
            if row['condition'] in ('baseline', condition): tables[(row['seed'], row['condition'])][row['sample_id']] = row
        reference = tables[(seeds[0], 'baseline')]
        ids = sorted(i for i in reference if all(t[i]['logit'] is not None for t in tables.values()))
        y = np.array([reference[i]['label'] == 'fake' for i in ids], dtype=bool)
        groups = np.array([reference[i]['group_id'] for i in ids])
        values = np.array([[[tables[(s, c)][i]['logit'] for i in ids]
                            for c in ('baseline', condition)] for s in seeds])
        arrays.append((y, groups, values))
    group_sets = [set(g.tolist()) for _, g, _ in arrays]
    shared = group_sets[0] & group_sets[1]
    eligible = all(len(g) >= 2 for g in group_sets) and all(y.any() and (~y).any() for y, _, _ in arrays)
    distribution = []
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    global_groups = sorted(group_sets[0] | group_sets[1])
    clusters = [[np.flatnonzero(g == group) for group in (global_groups if shared else sorted(group_sets[d]))]
                for d, (_, g, _) in enumerate(arrays)]
    if eligible:
        for _ in range(draws):
            selected = [rngs[0].integers(0, len(global_groups), len(global_groups))] * 2 if shared else [
                rng.integers(0, len(c), len(c)) for rng, c in zip(rngs, clusters)]
            delta = []
            for (y, _, scores), groups, chosen in zip(arrays, clusters, selected):
                ix = np.concatenate([groups[i] for i in chosen])
                if not len(ix) or not y[ix].any() or y[ix].all(): break
                delta.append(float(np.mean([_auc(y[ix], v[1, ix]) - _auc(y[ix], v[0, ix]) for v in scores])))
            if len(delta) == 2: distribution.append(delta[1] - delta[0])
    per_seed = [{'seed': a['seed'], 'external_minus_source_delta': b['auroc_delta'] - a['auroc_delta']
                 if a['auroc_delta'] is not None and b['auroc_delta'] is not None else None}
                for a, b in zip(checks[0]['per_seed'], checks[1]['per_seed'])]
    values = [r['external_minus_source_delta'] for r in per_seed]
    valid = all(v is not None for v in values)
    return {'condition': condition, 'kind': 'descriptive_external_minus_source_degradation_delta',
            'mean_delta_contrast': float(np.mean(values)) if valid else None,
            'seed_contrasts': per_seed, 'seed_contrast_sd': float(np.std(values, ddof=1)) if valid and len(values) > 1 else None,
            'pointwise_95_interval': np.quantile(distribution, [.025, .975]).tolist() if len(distribution) / draws >= .95 else None,
            'valid_bootstrap_draws': len(distribution), 'requested_draws': draws,
            'known_shared_group_count': len(shared), 'resampling': 'joint_global_groups' if shared else 'independent_domain_groups',
            'paired_coverage_by_domain': [c['paired_coverage'] for c in checks],
            'interpretation': 'Exploratory descriptive contrast, not causal domain-shift attribution; unknown identity overlap remains unresolved.'}
