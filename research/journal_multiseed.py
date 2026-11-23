"""Paired source-group uncertainty without treating training seeds as samples."""
import numpy as np
from research.journal_evaluation import _auc, logit_metrics


def paired_multiseed(records, condition, thresholds, draws=2000, seed=20261103, family_size=1):
    """One configuration/domain; complete cases shared by all selected seeds.

    Group draws are identical across fitted seeds. Intervals describe source
    sampling conditional on these fitted heads, not population training risk.
    """
    if condition == 'baseline' or draws < 1 or family_size < 1:
        raise ValueError('Nonbaseline condition and positive draw/family counts required')
    seeds = sorted(thresholds)
    if not seeds: raise ValueError('Selected seed thresholds are required')
    tables = {(s,c): {} for s in seeds for c in ('baseline', condition)}
    contexts = set()
    for row in records:
        if row['condition'] not in ('baseline', condition): continue
        key = (row['seed'],row['condition'])
        if key not in tables: raise ValueError('Unexpected seed in paired predictions')
        contexts.add((row['model_id'],row['domain']))
        if row['sample_id'] in tables[key]: raise ValueError('Duplicate sample prediction')
        if row['logit'] is None and not row.get('error'): raise ValueError('Failure needs an error')
        if row['label'] not in ('real','fake') or not row['group_id']: raise ValueError('Invalid label/group')
        if row['logit'] is not None and not np.isfinite(row['logit']): raise ValueError('Nonfinite logit')
        tables[key][row['sample_id']] = row
    if len(contexts) != 1: raise ValueError('One model/domain required')
    ids = sorted(tables[(seeds[0],'baseline')])
    if not ids or any(set(t)!=set(ids) for t in tables.values()):
        raise ValueError('Every seed/condition needs the same explicit sample records')
    reference = tables[(seeds[0],'baseline')]
    for table in tables.values():
        for sample in ids:
            if any(table[sample].get(k)!=reference[sample].get(k) for k in ('label','group_id','asset_sha256')):
                raise ValueError('Paired label/group/asset mismatch')
    common = [i for i in ids if all(t[i]['logit'] is not None for t in tables.values())]
    y = np.array([reference[i]['label']=='fake' for i in common])
    groups = np.array([reference[i]['group_id'] for i in common])
    unique = np.unique(groups)
    a = [np.array([tables[(s,'baseline')][i]['logit'] for i in common]) for s in seeds]
    b = [np.array([tables[(s,condition)][i]['logit'] for i in common]) for s in seeds]
    per_seed = []
    for s, first, second in zip(seeds,a,b):
        am,bm = logit_metrics(y,first,thresholds[s]),logit_metrics(y,second,thresholds[s])
        delta = bm['auroc']-am['auroc'] if am['auroc'] is not None else None
        per_seed.append({'seed':s,'baseline':am,'condition':bm,'auroc_delta':delta})
    valid = bool(y.any() and (~y).any())
    changes = [r['auroc_delta'] for r in per_seed] if valid else []
    distribution=[]
    if valid and len(unique)>=2:
        rng=np.random.default_rng(seed); clusters=[np.flatnonzero(groups==g) for g in unique]
        for _ in range(draws):
            ix=np.concatenate([clusters[i] for i in rng.integers(0,len(unique),len(unique))])
            if not y[ix].any() or y[ix].all(): continue
            distribution.append(float(np.mean([_auc(y[ix], second[ix])-_auc(y[ix], first[ix]) for first,second in zip(a,b)])))
    def interval(alpha):
        return np.quantile(distribution,[alpha/2,1-alpha/2]).tolist() if len(distribution)/draws>=.95 else None
    return {'condition':condition,'seeds':seeds,'eligible_samples':len(ids),'paired_samples':len(common),
            'paired_coverage':len(common)/len(ids),'paired_groups':len(unique),
            'paired_class_coverage':{label:sum(reference[i]['label']==label for i in common)/sum(reference[i]['label']==label for i in ids)
                                     if any(reference[i]['label']==label for i in ids) else None for label in ('real','fake')},
            'per_seed':per_seed,'mean_auroc_delta':float(np.mean(changes)) if changes else None,
            'seed_delta_sd':float(np.std(changes,ddof=1)) if len(changes)>1 else None,
            'pointwise_95_interval':interval(.05),'family_adjusted_interval':interval(.05/family_size),
            'family_size':family_size,'valid_bootstrap_draws':len(distribution),'requested_draws':draws,
            'bootstrap_seed':seed,'interval_scope':'group uncertainty conditional on fitted seeds; seed SD reported separately'}
