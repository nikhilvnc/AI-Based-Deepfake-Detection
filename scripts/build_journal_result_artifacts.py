"""Create paper-facing tables/figures from verified results, without reanalysis."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/journal-reporting-libs'))
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from research.protocol import fingerprint
from research.journal_training import atomic_json, digest_json

MODELS = ['resnet18_linear', 'vit_b16_linear']
DOMAINS = ['OpenForensics-reused-source-test', 'DeepfakeTIMIT-HQ-with-VidTIMIT-real']
NAMES = {'resnet18_linear': 'ResNet18 + linear head', 'vit_b16_linear': 'ViT-B16 + linear head',
         DOMAINS[0]: 'Reused source', DOMAINS[1]: 'External DeepfakeTIMIT'}
SHORT = {'jpeg_50': 'JPEG 50', 'resize_50': 'Resize 50%', 'blur_10': 'Blur radius 1'}
COLORS = ['#176b93', '#b45623']


def number(value, digits=4):
    return 'undefined' if value is None else f'{value:.{digits}f}'


def interval(value):
    return 'undefined' if value is None else f'[{value[0]:.4f}, {value[1]:.4f}]'


def save_figure(fig, destination, name):
    fig.savefig(destination/f'{name}.png', dpi=220, facecolor='white')
    fig.savefig(destination/f'{name}.svg', facecolor='white')
    plt.close(fig)


def figures(metrics, plan, destination):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    recipes = [('JPEG quality', ['baseline','jpeg_90','jpeg_70','jpeg_50','jpeg_30'], ['Base','90','70','50','30']),
               ('Resize retained size (%)', ['baseline','resize_75','resize_50','resize_25'], ['Base','75','50','25']),
               ('Gaussian blur radius (pixels)', ['baseline','blur_05','blur_10','blur_20'], ['Base','0.5','1','2'])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for row, domain in enumerate(DOMAINS):
        for col, (label, conditions, ticks) in enumerate(recipes):
            ax = axes[row, col]
            for model, color in zip(MODELS, COLORS):
                absolute = metrics['models'][model][domain]['absolute_available_case_metrics']
                values = np.array([[v['auroc'] for v in absolute[c].values()] for c in conditions], dtype=float)
                x = np.arange(len(conditions))
                ax.plot(x, values.mean(axis=1), color=color, marker='o', markersize=4, label=NAMES[model])
                ax.fill_between(x, values.min(axis=1), values.max(axis=1), alpha=.15, color=color)
            ax.axhline(.5, color='#888888', lw=.8, ls='--'); ax.set_ylim(0, 1.02)
            ax.set_xticks(range(len(ticks)), ticks); ax.set_xlabel(label)
            ax.grid(axis='y', alpha=.18)
            if col == 0: ax.set_ylabel(NAMES[domain]+'\nRaw-logit AUROC')
    fig.suptitle('Detection ranking under controlled image degradation', fontsize=15, y=.98)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.94), ncol=2, frameon=False)
    fig.text(.5,.02,'Lines: mean of three fitted heads. Shading: seed min–max, not a confidence interval. Base: dataset baseline.', ha='center', fontsize=9)
    fig.subplots_adjust(top=.84, bottom=.12, hspace=.4, wspace=.12)
    save_figure(fig, destination, 'degradation-auroc')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), sharex=True)
    extrema = [0.]
    for ax, domain in zip(axes, DOMAINS):
        labels = []; index = 0
        for model, color in zip(MODELS, COLORS):
            for condition in plan['primary_conditions']:
                value = metrics['models'][model][domain]['primary_joint_cohort_paired'][condition]
                bound = value['family_adjusted_interval']; mean = value['mean_auroc_delta']
                labels.append(NAMES[model].split(' +')[0]+' · '+SHORT[condition])
                if bound is not None:
                    ax.hlines(index, *bound, color=color, lw=2); extrema.extend(bound)
                if mean is not None: ax.scatter(mean, index, color=color, s=32, zorder=3); extrema.append(mean)
                index += 1
        ax.axvline(0, color='#777777', ls='--', lw=1); ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis(); ax.set_title(NAMES[domain]); ax.set_xlabel('AUROC change: degraded minus baseline')
        ax.grid(axis='x', alpha=.15)
    margin = max(.03, (max(extrema)-min(extrema))*.08)
    axes[0].set_xlim(min(extrema)-margin, max(extrema)+margin)
    fig.suptitle('Primary paired degradation effects', fontsize=15)
    fig.text(.5,.025,'Group-bootstrap intervals with Bonferroni adjustment for 12 comparisons; conditional on the three fitted heads.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.93)); save_figure(fig, destination, 'paired-auroc-effects')


def build(run, verification, destination):
    check = json.loads((verification/'verification.json').read_text())
    if not check['passed'] or Path(check['source_run']).resolve() != run.resolve(): raise ValueError('Verified source run required')
    hashes = json.loads((verification/'artifact-hashes.json').read_text())
    for path, digest in hashes.items():
        if fingerprint(run/path) != digest: raise ValueError(f'Verified artifact changed: {path}')
    plan = json.loads((run/'final-freeze.json').read_text()); status = json.loads((run/'status.json').read_text())
    metrics = json.loads((run/'metrics.json').read_text())
    if not status['complete'] or digest_json(plan) != check['freeze_sha256']: raise ValueError('Completed frozen run required')
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for model in MODELS:
        for domain in DOMAINS:
            for condition, seeds in metrics['models'][model][domain]['absolute_available_case_metrics'].items():
                for seed, values in seeds.items():
                    row = dict(configuration=model, domain=domain, condition=condition, seed=seed)
                    row.update({k: v for k,v in values.items() if not isinstance(v, dict)})
                    for field in ('class_coverage','failed_by_class'):
                        row.update({field+'_'+k: v for k,v in values[field].items()})
                    rows.append(row)
    with (destination/'condition-metrics-per-seed.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    figures(metrics, plan, destination)
    lines = ['# Verified journal results — 4 November 2026', '',
             'Controlled still-image evaluation of frozen detector configurations. No model, threshold or application setting was changed from final-test results.', '',
             f'Final freeze: `{check["freeze_sha256"]}`. {check["model_image_files"]:,} model/image records; {check["prediction_records"]:,} score-or-failure records.',
             f'Independent checks reproduced {check["independent_absolute_metric_tables"]} absolute metric tables and all {check["independent_primary_interval_checks"]} primary paired intervals at absolute tolerance 1e-10.', '',
             '## Dataset roles and coverage', '',
             '| Domain | Eligible real / fake | Prepared real / fake | Known groups | Role |',
             '| --- | ---: | ---: | ---: | --- |']
    for domain in DOMAINS:
        selected = [r for r in plan['inputs'] if r['domain'] == domain]
        count = Counter(r['label'] for r in selected); prepared = Counter(r['label'] for r in selected if not r['preparation_error'])
        lines.append(f'| {NAMES[domain]} | {count["real"]} / {count["fake"]} | {prepared["real"]} / {prepared["fake"]} | {len({r["group_id"] for r in selected})} | '+
                     ('Historically inspected source test' if domain == DOMAINS[0] else 'Fresh before frozen inference; older controlled generator')+' |')
    lines += ['', 'The 40 external preparation failures are 20 misaligned real/fake utterance pairs, not classifier mistakes. They remain in eligible denominators. Derivatives and seeds are not independent samples. Source identities and pretraining overlap remain unresolved.', '',
              '## RQ1: baseline detector configurations', '',
              'Means are across three fitted heads, not an ensemble. Intervals are pointwise 95% connected-group estimates on the all-condition/all-seed complete cohort, conditional on those heads.', '',
              '| Configuration / domain | AUROC [interval] | Balanced accuracy [interval] | Fake recall | FPR | AP | Scored fake prevalence | Coverage |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for model in MODELS:
        for domain in DOMAINS:
            result = metrics['models'][model][domain]; base = metrics['means_across_fitted_seeds'][model][domain]['baseline']
            ci = result['baseline_joint_cohort_intervals']['intervals']
            prevalence = next(iter(result['absolute_available_case_metrics']['baseline'].values()))['scored_fake_prevalence']
            lines.append(f'| {NAMES[model]} / {NAMES[domain]} | {number(base["auroc"])} {interval(ci["auroc"])} | {number(base["balanced_accuracy"])} {interval(ci["balanced_accuracy"])} | '+
                ' | '.join(number(base[k]) for k in ('fake_recall','fpr','average_precision'))+f' | {number(prevalence)} | {number(base["coverage"])} |')
    lines += ['', 'Baseline seed standard deviations and class-rate intervals:', '',
              '| Configuration / domain | AUROC seed SD | Balanced-accuracy seed SD | Fake-recall interval | FPR interval |',
              '| --- | ---: | ---: | --- | --- |']
    for model in MODELS:
        for domain in DOMAINS:
            b = metrics['models'][model][domain]['baseline_joint_cohort_intervals']; sd = b.get('seed_standard_deviation', {})
            lines.append(f'| {NAMES[model]} / {NAMES[domain]} | {number(sd.get("auroc"))} | {number(sd.get("balanced_accuracy"))} | {interval(b["intervals"]["fake_recall"])} | {interval(b["intervals"]["fpr"])} |')
    lines += ['', 'All individual-seed confusion counts, AP, prevalence, failure/coverage values and thresholds are in `condition-metrics-per-seed.csv`.',
              'Degenerate intervals such as [0, 0] for recall/FPR and [0.5, 0.5] for balanced accuracy arise when every resampled group has the same observed all-real decision pattern. They do not establish zero deployment uncertainty or a population rate bound.', '',
              '## RQ2: controlled degradation', '', '![Degradation AUROC](degradation-auroc.png)', '',
              'The curve shading is seed range, not sampling uncertainty. The combined resize/JPEG condition is included in the CSV; the three panels show the individual processing families.', '',
              '| Configuration / domain | Primary condition | Mean AUROC delta | Pointwise interval | Family-adjusted interval | Seed delta SD | Paired groups |',
              '| --- | --- | ---: | --- | --- | ---: | ---: |']
    for model in MODELS:
        for domain in DOMAINS:
            for c, p in metrics['models'][model][domain]['primary_joint_cohort_paired'].items():
                lines.append(f'| {NAMES[model]} / {NAMES[domain]} | {SHORT[c]} | {number(p["mean_auroc_delta"])} | {interval(p["pointwise_95_interval"])} | {interval(p["family_adjusted_interval"])} | {number(p["seed_delta_sd"])} | {p["paired_groups"]} |')
    lines += ['', '![Paired effects](paired-auroc-effects.png)', '',
              'All conditions stay paired within groups. The primary family has 12 comparisons; 2,000 bootstrap draws give limited tail resolution for adjusted intervals. Seed SD is separate from group uncertainty.', '',
              '## Exploratory cross-domain contrasts', '',
              'External-minus-source change is descriptive, not a causal domain-shift effect. Different forgery/content/encoding/crop histories and unknown identity overlap remain confounders.', '',
              '| Configuration | Condition | External-minus-source AUROC delta | Pointwise interval | Seed SD |',
              '| --- | --- | ---: | --- | ---: |']
    for model in MODELS:
        for c, p in metrics['exploratory_cross_domain_contrasts'][model].items():
            lines.append(f'| {NAMES[model]} | {SHORT[c]} | {number(p["mean_delta_contrast"])} | {interval(p["pointwise_95_interval"])} | {number(p["seed_contrast_sd"])} |')
    lines += ['', '## Runtime and interpretation limits', '',
              f'Complete worker time, including validation/loading, inference and reporting: {status["elapsed_seconds_total"]/60:.2f} minutes. The worker reached summarization within the frozen two-hour inference cap. Controlled score-only CPU timing is a separate development measurement; do not infer latency from total matrix time.', '',
              'Only 16 external subject-pair groups support the external intervals. Results do not establish modern-generator coverage, video-level performance, calibrated confidence, universal authenticity detection or a causal architecture advantage. The source test was historically inspected; the external dataset is now inspected and must not be reused as a fresh holdout after tuning.', '',
              'The fixed threshold estimates describe source-selected operating points. Poor external recall must not be repaired by selecting a threshold on this holdout. Optional RQ3 remains deferred. Journal novelty and target-journal fit remain unresolved.', '',
              '## Reproducibility', '',
              'The adjacent artifact manifest binds the original verified metrics, final protocol, independent verification and this generator. PNG and SVG figures share the same numeric data. No media crops or transformed dataset images are redistributed in this report.', '']
    (destination/'results.md').write_text('\n'.join(lines), encoding='utf-8')
    files = [p for p in destination.iterdir() if p.is_file()]
    atomic_json(destination/'artifact-manifest.json', dict(source_run=str(run), freeze_sha256=digest_json(plan),
        source_metrics_sha256=fingerprint(run/'metrics.json'), verification_sha256=fingerprint(verification/'verification.json'),
        generator_sha256=fingerprint(__file__), matplotlib=matplotlib.__version__, numpy=np.__version__,
        artifacts={p.name: fingerprint(p) for p in files}))
    print(json.dumps({'output': str(destination), 'tables': len(rows), 'figures': 2}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'output/research/journal-final-v1-20261104')
    parser.add_argument('--verification', type=Path, default=ROOT/'output/research/journal-final-verification-20261104')
    parser.add_argument('--output', type=Path, default=ROOT/'output/research/journal-results-20261104')
    args = parser.parse_args(); build(args.run, args.verification, args.output)
