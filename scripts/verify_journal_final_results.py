"""Read-only independent metric/primary-interval audit of a completed final run."""
import argparse
from collections import Counter
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_training import atomic_json, digest_json
from research.protocol import fingerprint
from scripts.run_journal_final import read_saved, validate_freeze


def compare(actual, expected, context):
    if isinstance(expected, dict):
        for key, value in expected.items(): compare(actual[key], value, f'{context}/{key}')
    elif expected is None or isinstance(expected, (str, bool)):
        if actual != expected: raise ValueError(f'{context}: {actual!r} != {expected!r}')
    elif not np.allclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f'{context}: numeric disagreement')


def independent_metrics(rows, threshold):
    present = [r for r in rows if r['logit'] is not None]
    real = [r['logit'] for r in present if r['label'] == 'real']
    fake = [r['logit'] for r in present if r['label'] == 'fake']
    tp = sum(s >= threshold for s in fake); fp = sum(s >= threshold for s in real)
    fn, tn = len(fake) - tp, len(real) - fp
    auc = float(np.mean((np.array(fake)[:, None] > real) + .5 * (np.array(fake)[:, None] == real))) if real and fake else None
    # AP: traverse distinct score blocks, directly count real/fake at each cut.
    ap = None
    if fake:
        ap = sum(sum(s == cut for s in fake) / len(fake) *
                 (sum(s >= cut for s in fake) / sum(r['logit'] >= cut for r in present))
                 for cut in set(fake))
    recall = tp / len(fake) if fake else None; fpr = fp / len(real) if real else None
    class_counts = Counter(r['label'] for r in rows)
    scored_counts = Counter(r['label'] for r in present)
    return dict(total=len(rows), scored=len(present), failed=len(rows)-len(present),
                coverage=len(present)/len(rows) if rows else 0.,
                class_coverage={c: scored_counts[c]/class_counts[c] if class_counts[c] else None for c in ('real', 'fake')},
                failed_by_class={c: class_counts[c]-scored_counts[c] for c in ('real', 'fake')},
                eligible_fake_prevalence=class_counts['fake']/len(rows) if rows else None,
                scored_fake_prevalence=len(fake)/len(present) if present else None,
                auroc=auc, average_precision=ap, balanced_accuracy=(recall + 1 - fpr)/2 if recall is not None and fpr is not None else None,
                fake_recall=recall, real_recall=1-fpr if fpr is not None else None, fpr=fpr,
                tp=tp, fp=fp, tn=tn, fn=fn, threshold_logit=threshold, ranking_input='raw_logit')


def concordance_kernel(y, scores, g, group_count):
    """Independent histogram formulation of positive/negative group concordance."""
    p, n = np.flatnonzero(y), np.flatnonzero(~y)
    codes = g[p, None] * group_count + g[n]
    credit = (scores[p, None] > scores[n]).astype(float) + .5*(scores[p, None] == scores[n])
    return np.bincount(codes.ravel(), weights=credit.ravel(), minlength=group_count**2).reshape(group_count, group_count)


def independent_primary(rows, seeds, conditions, primary, draws, random_seed, family):
    tables = {(s, c): {} for s in seeds for c in conditions}
    for row in rows: tables[row['seed'], row['condition']][row['sample_id']] = row
    ids = sorted(i for i in tables[seeds[0], 'baseline'] if all(t[i]['logit'] is not None for t in tables.values()))
    reference = tables[seeds[0], 'baseline']; groups = sorted({reference[i]['group_id'] for i in ids})
    y = np.array([reference[i]['label'] == 'fake' for i in ids], dtype=bool)
    g = np.array([groups.index(reference[i]['group_id']) for i in ids], dtype=int)
    output = {}
    usable = len(groups) >= 2 and y.any() and (~y).any()
    weights = None
    if usable:
        # Match the frozen group draws, but evaluate weighted pairwise concordance
        # instead of duplicating sample rows and reranking scores.
        rng = np.random.default_rng(random_seed)
        weights = np.array([np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups)) for _ in range(draws)])
        p = np.bincount(g[y], minlength=len(groups)); n = np.bincount(g[~y], minlength=len(groups))
        denominators = (weights @ p) * (weights @ n); valid = denominators > 0
    for condition in primary:
        differences = []; point = []
        for seed in seeds:
            a = np.array([tables[seed, 'baseline'][i]['logit'] for i in ids])
            b = np.array([tables[seed, condition][i]['logit'] for i in ids])
            if y.any() and (~y).any():
                ka = concordance_kernel(y, a, g, len(groups)); kb = concordance_kernel(y, b, g, len(groups))
                differences.append(kb-ka); point.append(float((kb-ka).sum()/(y.sum()*(~y).sum())))
        dist = np.array([])
        if usable:
            dist = np.einsum('bi,ij,bj->b', weights[valid], np.mean(differences, axis=0), weights[valid], optimize=True)/denominators[valid]
        output[condition] = dict(paired_samples=len(ids), paired_groups=len(groups),
            mean_auroc_delta=float(np.mean(point)) if point else None,
            seed_delta_sd=float(np.std(point, ddof=1)) if len(point) > 1 else None,
            valid_bootstrap_draws=len(dist), requested_draws=draws, family_size=family,
            pointwise_95_interval=np.quantile(dist, [.025, .975]).tolist() if len(dist)/draws >= .95 else None,
            family_adjusted_interval=np.quantile(dist, [.025/family, 1-.025/family]).tolist() if len(dist)/draws >= .95 else None)
    return output


def verify(run, destination):
    status = json.loads((run/'status.json').read_text())
    if not status.get('complete') or status['stage'] != 'completed': raise ValueError('Final run is not completed')
    if (run/'run.lock').exists(): raise ValueError('Worker lock still present')
    plan = json.loads((run/'final-freeze.json').read_text()); frozen = digest_json(plan)
    validate_freeze(plan)
    if status['freeze_sha256'] != frozen: raise ValueError('Status/freeze binding mismatch')
    saved, _ = read_saved(run, plan, frozen)
    expected = len(plan['models'])*len(plan['inputs'])
    if len(saved) != expected: raise ValueError('Missing model/image files')
    metrics = json.loads((run/'metrics.json').read_text())
    if metrics['freeze_sha256'] != frozen: raise ValueError('Metrics/freeze binding mismatch')
    checks = 0; primary_checks = 0; failures = Counter(); records_count = 0
    for model, spec in plan['models'].items():
        records = [r for (m, _), payload in saved.items() if m == model for r in payload['records']]
        records_count += len(records); failures.update(r['error'] for r in records if r['logit'] is None)
        for domain in sorted({r['domain'] for r in records}):
            part = [r for r in records if r['domain'] == domain]
            result = metrics['models'][model][domain]
            for condition in plan['conditions']:
                for head in spec['heads']:
                    selected = [r for r in part if r['seed'] == head['seed'] and r['condition'] == condition]
                    compare(result['absolute_available_case_metrics'][condition][str(head['seed'])],
                            independent_metrics(selected, head['threshold_logit']), f'{model}/{domain}/{condition}/{head["seed"]}')
                    checks += 1
            primary = independent_primary(part, sorted(h['seed'] for h in spec['heads']), plan['conditions'], plan['primary_conditions'],
                                           plan['bootstrap_draws'], plan['bootstrap_seed'], plan['primary_family_size'])
            compare(result['primary_joint_cohort_paired'], primary, f'{model}/{domain}/primary')
            primary_checks += len(primary)
    if records_count != status['total_prediction_records']: raise ValueError('Status record count differs')
    paths = list((run/'predictions').rglob('*.json')) + [run/n for n in ('final-freeze.json','status.json','metrics.json','report.md')]
    report = dict(passed=True, source_run=str(run), freeze_sha256=frozen,
                  model_image_files=len(saved), prediction_records=records_count, failure_records=dict(failures),
                  independent_absolute_metric_tables=checks, independent_primary_interval_checks=primary_checks,
                  absolute_tolerance=1e-10, verifier_sha256=fingerprint(__file__), numpy_version=np.__version__,
                  limitations=['No model inference repeated.', 'Baseline and cross-domain interval algorithms are covered by synthetic tests; only primary paired intervals independently recomputed here.',
                               'Integrity/metric checks do not establish dataset representativeness or identity independence.'])
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination/'artifact-hashes.json', {str(p.relative_to(run)): fingerprint(p) for p in sorted(paths)})
    atomic_json(destination/'verification.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'output/research/journal-final-v1-20261104')
    parser.add_argument('--output', type=Path, default=ROOT/'output/research/journal-final-verification-20261104')
    args = parser.parse_args(); verify(args.run, args.output)
