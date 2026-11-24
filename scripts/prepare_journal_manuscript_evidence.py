"""Populate manuscript tables from verified metrics and record their provenance."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'output/research/journal-final-v1-20261104'
VERIFY = ROOT/'output/research/journal-final-verification-20261104'
OUT = ROOT/'output/research/journal-manuscript-20261104'
DRAFT = ROOT/'docs/JOURNAL_MANUSCRIPT_DRAFT.md'
MODELS = ['resnet18_linear','vit_b16_linear']
DOMAINS = ['OpenForensics-reused-source-test','DeepfakeTIMIT-HQ-with-VidTIMIT-real']
LABEL = dict(zip(MODELS+DOMAINS, ['ResNet18','ViT-B/16','Reused source','External']))


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def number(x): return 'undefined' if x is None else f'{x:.4f}'
def interval(x): return 'undefined' if x is None else f'[{x[0]:.4f}, {x[1]:.4f}]'


def main():
    if OUT.exists(): raise ValueError('Preserve existing manuscript evidence; use a new version for revisions')
    verification = read(VERIFY/'verification.json'); hashes = read(VERIFY/'artifact-hashes.json')
    if not verification['passed']: raise ValueError('Verified results required')
    for name in ['metrics.json','final-freeze.json','status.json']:
        if sha(RUN/name) != hashes[name]: raise ValueError(f'Verified result changed: {name}')
    metrics = read(RUN/'metrics.json'); plan = read(RUN/'final-freeze.json'); status = read(RUN/'status.json')
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if not status['complete'] or digest != verification['freeze_sha256'] or metrics['freeze_sha256'] != digest:
        raise ValueError('Completed frozen bindings required')
    for path, expected in plan['code_sha256'].items():
        if sha(ROOT/path) != expected: raise ValueError(f'Frozen code changed: {path}')
    entries = []
    def evidence(source, path, value):
        entries.append({'source': source, 'json_path_components': path, 'value': value})
        return value
    baseline = ['| Configuration | Domain | AUROC [pointwise interval] | Balanced accuracy | Fake recall | FPR | AP | Coverage |',
                '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    primary = ['| Configuration | Domain | Condition | Mean AUROC change | Family-adjusted interval | Seed SD |',
               '| --- | --- | --- | ---: | --- | ---: |']
    thresholds = ['| Configuration | Head seed | Threshold logit |', '| --- | ---: | ---: |']
    for model in MODELS:
        for domain in DOMAINS:
            path = ['means_across_fitted_seeds',model,domain,'baseline']
            base = evidence('metrics.json', path, metrics['means_across_fitted_seeds'][model][domain]['baseline'])
            path = ['models',model,domain,'baseline_joint_cohort_intervals']
            b = evidence('metrics.json', path, metrics['models'][model][domain]['baseline_joint_cohort_intervals'])
            baseline.append(f'| {LABEL[model]} | {LABEL[domain]} | {number(base["auroc"])} {interval(b["intervals"]["auroc"])} | '+
                ' | '.join(number(base[k]) for k in ['balanced_accuracy','fake_recall','fpr','average_precision','coverage'])+' |')
            for condition in plan['primary_conditions']:
                path = ['models',model,domain,'primary_joint_cohort_paired',condition]
                p = evidence('metrics.json', path, metrics['models'][model][domain]['primary_joint_cohort_paired'][condition])
                primary.append(f'| {LABEL[model]} | {LABEL[domain]} | {condition} | {number(p["mean_auroc_delta"])} | {interval(p["family_adjusted_interval"])} | {number(p["seed_delta_sd"])} |')
        for index, head in enumerate(plan['models'][model]['heads']):
            evidence('final-freeze.json', ['models',model,'heads',index,'threshold_logit'], head['threshold_logit'])
            thresholds.append(f'| {LABEL[model]} | {head["seed"]} | {head["threshold_logit"]:.9f} |')
    for model in MODELS:
        evidence('metrics.json', ['exploratory_cross_domain_contrasts',model], metrics['exploratory_cross_domain_contrasts'][model])
    draft = DRAFT.read_text(encoding='utf-8')
    for name, table in [('BASELINE',baseline),('PRIMARY',primary),('THRESHOLDS',thresholds)]:
        pattern = f'<!-- BEGIN VERIFIED {name} -->.*?<!-- END VERIFIED {name} -->'
        replacement = f'<!-- BEGIN VERIFIED {name} -->\n'+'\n'.join(table)+f'\n<!-- END VERIFIED {name} -->'
        draft, count = re.subn(pattern, lambda _: replacement, draft, flags=re.S)
        if count != 1: raise ValueError(f'Table marker count differs: {name}')
    # Check high-level completion facts and the quoted confusion pattern directly.
    if status['total_prediction_records'] != 125712 or verification['model_image_files'] != 3492:
        raise ValueError('Manuscript completion counts differ')
    if sum(verification['failure_records'].values()) != 2880: raise ValueError('Failure counts differ')
    for model in MODELS:
        for values in metrics['models'][model][DOMAINS[1]]['absolute_available_case_metrics']['baseline'].values():
            if [values[k] for k in ['tp','fn','tn','fp']] != [0,300,300,0]: raise ValueError('External baseline statement differs')
    citations = set(int(x) for x in re.findall(r'\[(\d+)\]', draft))
    references = set(int(x) for x in re.findall(r'^(\d+)\. ', draft.split('## References')[1], re.M))
    if citations != references: raise ValueError('Citation/reference numbering differs')
    OUT.mkdir(parents=True)
    DRAFT.write_text(draft, encoding='utf-8')
    sources = [RUN/n for n in ['metrics.json','final-freeze.json','status.json']] + [VERIFY/'verification.json', VERIFY/'artifact-hashes.json',
        ROOT/'data/research/journal-source-v1/audit.json', ROOT/'output/research/journal-cpu-20261103/results.json',
        ROOT/'output/research/journal-cross-dataset-audit-20261103/report.json', ROOT/'research/configs/journal_open_holdout_preparation_v1.json']
    ledger = {'date': '2026-11-04', 'role': 'Manuscript table provenance; no new experiment', 'freeze_sha256': digest,
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources}, 'table_evidence': entries,
              'draft_sha256': sha(DRAFT), 'generator_sha256': sha(__file__),
              'checks': {'baseline_rows': 4, 'primary_rows': 12, 'head_thresholds': 6, 'references': len(references),
                         'complete_record_counts': True, 'external_baseline_confusions': True},
              'limits': 'Tables and stated completion/confusion counts checked mechanically; narrative interpretation, author metadata and publication readiness require author review.'}
    (OUT/'evidence-ledger.json').write_text(json.dumps(ledger, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    checked_links = []
    for target in re.findall(r'\]\(([^)]+)\)', draft):
        if target.startswith(('https://','http://','#')): continue
        path = (DRAFT.parent/target).resolve()
        if not path.is_file(): raise ValueError(f'Missing local link: {target}')
        checked_links.append(target)
    print(json.dumps({'draft': str(DRAFT), 'words': len(draft.split()), 'linked_local_files': len(checked_links), **ledger['checks']}))


if __name__ == '__main__': main()
