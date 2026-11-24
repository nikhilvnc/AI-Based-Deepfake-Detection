import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from research.journal_evaluation import CONDITIONS
from research.journal_final import score_one, validate_sample_output
from research.journal_final_statistics import joint_condition_cohort, cross_domain_contrast, baseline_group_intervals
from research.journal_training import normalized_pixels, digest_json
import scripts.run_journal_final as runner


def image_row(tmp_path):
    path = tmp_path / 'image.png'
    Image.new('RGB', (64, 64), (80, 60, 40)).save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sample_id='sample', domain='fixture', label='real', group_id='g', asset_sha256=digest,
                crop_path=str(path), crop_sha256=digest, crop_box=[0, 0, 64, 64], preparation_error=None,
                baseline_path=str(path), baseline_sha256=digest)


class Encoder(nn.Module):
    def forward(self, values): return values.mean(dim=(1, 2, 3)).unsqueeze(1)


def heads():
    result = {}
    for seed in (17, 42, 73):
        head = nn.Linear(1, 1)
        with torch.no_grad(): head.weight.fill_(1); head.bias.fill_(0)
        result[seed] = head
    return result


def test_raw_logits_and_complete_grid_are_saved_without_probability_conversion(tmp_path):
    row = image_row(tmp_path)
    records = score_one(row, Encoder(), heads(), 'fixture_model', 'frozen')
    assert len(records) == 36
    with Image.open(row['crop_path']) as image: expected = normalized_pixels(image).mean().item()
    baseline = [r for r in records if r['condition'] == 'baseline']
    assert all(r['logit'] == pytest.approx(expected) and r['logit'] < 0 for r in baseline)
    payload = dict(sample_id=row['sample_id'], model_id='fixture_model', freeze_sha256='frozen',
                   records=records, elapsed_seconds_total=.25)
    validate_sample_output(payload, row, 'fixture_model', [17, 42, 73], CONDITIONS, 'frozen')


def test_preparation_failure_expands_to_every_condition_seed_without_reading_media(tmp_path):
    row = image_row(tmp_path)
    row.update(crop_path=None, crop_sha256=None, preparation_error='alignment_failure')
    records = score_one(row, None, heads(), 'fixture_model', 'frozen')
    assert len(records) == 36
    assert all(r['logit'] is None and r['error'] == 'alignment_failure' for r in records)


def test_condition_batch_size_preserves_predictions(tmp_path):
    row = image_row(tmp_path)
    single = score_one(row, Encoder(), heads(), 'm', 'f', condition_batch_size=1)
    batch = score_one(row, Encoder(), heads(), 'm', 'f')
    for first, second in zip(single, batch):
        assert first['logit'] == pytest.approx(second['logit'], abs=1e-6)
        assert {k: v for k, v in first.items() if k != 'logit'} == {k: v for k, v in second.items() if k != 'logit'}
    with pytest.raises(ValueError): score_one(row, Encoder(), heads(), 'm', 'f', condition_batch_size=0)


def test_changed_asset_and_nonfinite_inference_abort(tmp_path):
    row = image_row(tmp_path); changed = dict(row, crop_sha256='wrong')
    with pytest.raises(ValueError): score_one(changed, Encoder(), heads(), 'm', 'f')
    class BadEncoder(nn.Module):
        def forward(self, values): return torch.full((len(values), 1), float('nan'))
    with pytest.raises(RuntimeError): score_one(row, BadEncoder(), heads(), 'm', 'f')


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'label', 'freeze', 'nonfinite', 'error'])
def test_resume_rejects_corrupt_or_incomplete_records(tmp_path, change):
    row = image_row(tmp_path)
    records = score_one(row, Encoder(), heads(), 'm', 'f')
    if change == 'duplicate': records.append(dict(records[0]))
    if change == 'missing': records.pop()
    if change == 'label': records[0]['label'] = 'fake'
    if change == 'freeze': records[0]['freeze_sha256'] = 'changed'
    if change == 'nonfinite': records[0]['logit'] = float('nan')
    if change == 'error': records[0]['error'] = 'fake failure with numeric score'
    payload = dict(sample_id=row['sample_id'], model_id='m', freeze_sha256='f', records=records, elapsed_seconds_total=.1)
    with pytest.raises(ValueError): validate_sample_output(payload, row, 'm', [17, 42, 73], CONDITIONS, 'f')


def records(domain, reverse=False, shared=False):
    rows = []
    for group in range(4):
        for label in ('real', 'fake'):
            for seed in (17, 42):
                for condition in ('baseline', 'jpeg_50', 'blur_10'):
                    score = (group + 1) * (1 if label == 'fake' else -1)
                    if reverse and condition != 'baseline': score *= -1
                    rows.append(dict(sample_id=f'{domain}-{group}-{label}', asset_sha256=f'{domain}-{group}-{label}',
                        group_id=f'{"shared" if shared else domain}-{group}', domain=domain, model_id='m',
                        label=label, condition=condition, seed=seed, logit=score, error=None))
    return rows


def test_joint_cohort_preserves_condition_pairing_and_original_available_cases():
    rows = records('source'); rows[2].update(logit=None, error='failed blur')
    result = joint_condition_cohort(rows, ['baseline', 'jpeg_50', 'blur_10'], [17, 42])
    selected = [r for r in result if r['sample_id'] == rows[2]['sample_id']]
    assert len(selected) == 6 and all(r['logit'] is None for r in selected)
    assert rows[0]['logit'] is not None  # Original absolute-metric records are unmodified.
    with pytest.raises(ValueError): joint_condition_cohort(rows[:-1], ['baseline', 'jpeg_50', 'blur_10'], [17, 42])


@pytest.mark.parametrize('shared', [False, True])
def test_cross_domain_known_group_resampling_and_seed_contrast(shared):
    result = cross_domain_contrast(records('source', shared=shared), records('external', reverse=True, shared=shared),
                                    'jpeg_50', {17: 0, 42: 0}, draws=50)
    assert result['mean_delta_contrast'] == -1
    assert result['pointwise_95_interval'] == [-1, -1]
    assert result['seed_contrast_sd'] == 0
    assert result['known_shared_group_count'] == (4 if shared else 0)
    assert result['resampling'] == ('joint_global_groups' if shared else 'independent_domain_groups')


def test_all_failed_domain_suppresses_cross_domain_interval():
    external = records('external')
    for r in external: r.update(logit=None, error='unsupported')
    result = cross_domain_contrast(records('source'), external, 'jpeg_50', {17: 0, 42: 0}, draws=50)
    assert result['mean_delta_contrast'] is None and result['pointwise_95_interval'] is None
    assert result['paired_coverage_by_domain'] == [1., 0.]


def test_baseline_intervals_keep_seed_variability_separate():
    rows = records('source')
    for row in rows:
        if row['seed'] == 42: row['logit'] *= -1
    result = baseline_group_intervals(rows, {17: 0, 42: 0}, draws=100)
    assert result['paired_images'] == 8 and result['paired_groups'] == 4
    assert result['intervals']['auroc'] == [.5, .5]
    assert result['intervals']['fake_recall'] == [.5, .5]
    assert result['seed_standard_deviation']['auroc'] == pytest.approx(np.std([1, 0], ddof=1))


def test_baseline_all_failed_has_no_interval():
    rows = records('source')
    for row in rows: row.update(logit=None, error='failed')
    result = baseline_group_intervals(rows, {17: 0, 42: 0}, draws=100)
    assert result['paired_images'] == 0 and result['valid_draws'] == 0
    assert all(v is None for v in result['intervals'].values())


def test_report_integrates_complete_matrix_and_explicit_failures(tmp_path):
    models = ('resnet18_linear', 'vit_b16_linear')
    domains = ('OpenForensics-reused-source-test', 'DeepfakeTIMIT-HQ-with-VidTIMIT-real')
    conditions = ['baseline', 'jpeg_50', 'blur_10']
    plan = dict(models={m: {'heads': [{'seed': s, 'threshold_logit': 0} for s in (17, 42)]} for m in models},
                inputs=[{'domain': d} for d in domains], conditions=conditions, primary_conditions=conditions[1:],
                bootstrap_draws=20, bootstrap_seed=1, primary_family_size=8)
    saved = {}
    for model in models:
        for domain in domains:
            rows = records(domain)
            for row in rows:
                row['model_id'] = model
                if domain == domains[1] and row['sample_id'].endswith('0-real'):
                    row.update(logit=None, error='alignment_failure')
                saved.setdefault((model, row['sample_id']), {'records': []})['records'].append(row)
    runner.report_results(tmp_path, plan, saved)
    result = json.loads((tmp_path / 'metrics.json').read_text())
    assert result['models'][models[0]][domains[1]]['failure_reasons_by_condition_seed']['baseline']['17'] == {'alignment_failure': 1}
    assert result['means_across_fitted_seeds'][models[0]][domains[1]]['baseline']['coverage'] == 7 / 8
    assert (tmp_path / 'report.md').exists()


def test_completed_run_is_never_rewritten(tmp_path):
    freeze = {'fixture': True}
    (tmp_path / 'final-freeze.json').write_text(json.dumps(freeze))
    original = json.dumps({'stage': 'completed', 'freeze_sha256': digest_json(freeze)})
    (tmp_path / 'status.json').write_text(original)
    with pytest.raises(ValueError): runner.execute(tmp_path)
    assert (tmp_path / 'status.json').read_text() == original
    assert not (tmp_path / 'run.lock').exists()


def test_saved_samples_resume_and_preserve_cumulative_time(tmp_path):
    row = image_row(tmp_path)
    plan = {'models': {'m': {'heads': [{'seed': s} for s in (17, 42, 73)]}}, 'inputs': [row], 'conditions': list(CONDITIONS)}
    records = score_one(row, Encoder(), heads(), 'm', 'f')
    path = runner.output_path(tmp_path, 'm', row['sample_id']); path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(sample_id=row['sample_id'], model_id='m', freeze_sha256='f',
                                   records=records, elapsed_seconds_total=124.5)))
    saved, elapsed = runner.read_saved(tmp_path, plan, 'f')
    assert len(saved) == 1 and elapsed == 124.5
    (path.parent / 'unexpected.json').write_text('{}')
    with pytest.raises(ValueError): runner.read_saved(tmp_path, plan, 'f')
