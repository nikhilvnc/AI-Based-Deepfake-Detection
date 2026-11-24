import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from research.journal_evaluation import (
    CONDITIONS, PROCESSING_VERSION, apply_condition, baseline_canvas, logit_metrics,
    paired_condition_analysis, processing_environment, select_source_threshold,
)


def test_protocol_matches_executable_grid():
    config = json.loads((Path(__file__).resolve().parents[1] / 'research/configs/journal_protocol_v1.json').read_text())
    assert tuple(config['processing']['conditions']) == CONDITIONS
    assert config['processing']['version'] == PROCESSING_VERSION
    assert config['status'] == 'development_specification'
    assert not config['final_holdout_execution_enabled']
    assert config['bindings']['fresh_external_manifest'] is None


def test_degradations_are_deterministic_fixed_geometry_and_do_not_mutate_baseline():
    pixels = np.random.default_rng(8).integers(0, 256, (255, 309, 3), dtype=np.uint8)
    canvas = baseline_canvas(Image.fromarray(pixels))
    original = canvas.tobytes()
    assert len(CONDITIONS) == 12
    for condition in CONDITIONS:
        one = apply_condition(canvas, condition)
        assert one.size == (224, 224) and one.mode == 'RGB'
        assert one.tobytes() == apply_condition(canvas, condition).tobytes()
        assert canvas.tobytes() == original
        if condition != 'baseline':
            assert one.tobytes() != original
    expected = apply_condition(apply_condition(canvas, 'resize_50'), 'jpeg_50')
    assert expected.tobytes() == apply_condition(canvas, 'resize_50_jpeg_50').tobytes()
    assert processing_environment()['jpeg_codec']
    with pytest.raises(ValueError): apply_condition(Image.new('RGB', (20, 20)), 'baseline')
    with pytest.raises(ValueError): apply_condition(canvas, 'jpeg_999')


def test_raw_logits_keep_saturated_rank_and_ties_are_handled():
    # Sigmoid would collapse these four large values to 1.0 in float64.
    assert logit_metrics([0, 0, 1, 1], [1000, 1001, 1002, 1003])['auroc'] == 1.
    tied = logit_metrics([0, 1, 0, 1], [7, 7, 7, 7])
    assert tied['auroc'] == .5 and tied['average_precision'] == .5
    assert 'brier' not in tied and 'ece' not in tied
    reverse = logit_metrics([0, 0, 1, 1], [4, 3, 2, 1])
    assert reverse['auroc'] == 0
    assert reverse['average_precision'] == pytest.approx((1/3 + 2/4)/2)


def test_failures_and_single_class_do_not_become_successes():
    result = logit_metrics([0, 1, 1], [-2, None, 2])
    assert result['scored'] == 2 and result['failed'] == 1
    assert result['class_coverage'] == {'real': 1., 'fake': .5}
    assert result['failed_by_class'] == {'real': 0, 'fake': 1}
    assert result['tp'] == 1 and result['tn'] == 1
    assert logit_metrics([1], [4])['auroc'] is None
    assert logit_metrics([0, 1], [None, None])['balanced_accuracy'] is None
    for scores in ([np.nan], [np.inf]):
        with pytest.raises(ValueError, match='finite'): logit_metrics([0], scores)
    with pytest.raises(ValueError): logit_metrics([2], [1])
    with pytest.raises(ValueError): logit_metrics([0, 1], [1])


def test_threshold_matches_declared_balanced_accuracy_tie_break():
    y = [0, 1, 0, 1, 0, 1]
    scores = [-4., -3., -1., 1., 2., 3.]
    candidates = [*sorted(set(scores)), np.nextafter(max(scores), np.inf)]
    def objective(threshold):
        m = logit_metrics(y, scores, threshold)
        return m['balanced_accuracy'], -m['fpr'], -abs(threshold), threshold
    expected = max(candidates, key=objective)
    assert select_source_threshold(y, scores) == expected
    # All equal predictions: BA ties, fewer false positives wins.
    assert select_source_threshold([0, 1], [0., 0.]) > 0.
    with pytest.raises(ValueError): select_source_threshold([0, 1], [0, None])


def paired_rows():
    rows = []
    for group in range(5):
        for label in ('real', 'fake'):
            sign = 1 if label == 'fake' else -1
            for condition in ('baseline', 'jpeg_50'):
                score = sign * (group + 1) if condition == 'baseline' else -sign * (group + 1)
                rows.append(dict(sample_id=f'{group}/{label}', group_id=f'g{group}', label=label,
                                 condition=condition, logit=score, model_id='fixture', seed=42, domain='fixture'))
    return rows


def test_paired_group_bootstrap_matches_known_reversal_and_row_order_invariance():
    rows = paired_rows()
    a = paired_condition_analysis(rows, 'jpeg_50', 0, draws=40)
    b = paired_condition_analysis(list(reversed(rows)), 'jpeg_50', 0, draws=40)
    assert a == b
    assert a['paired_deltas']['auroc'] == -1
    assert a['auroc_delta_interval'] == [-1., -1.]
    assert a['paired_groups'] == 5 and a['bootstrap_valid_draws'] == 40
    assert a['paired_deltas']['fake_recall'] == -1
    # Different domains/models/seeds may never be silently pooled.
    rows[0]['seed'] = 73
    with pytest.raises(ValueError, match='one model'): paired_condition_analysis(rows, 'jpeg_50', 0)


def test_pairing_rejects_missing_duplicates_and_inconsistent_metadata():
    rows = paired_rows()
    with pytest.raises(ValueError, match='same explicit'): paired_condition_analysis(rows[:-1], 'jpeg_50', 0)
    with pytest.raises(ValueError, match='Duplicate'): paired_condition_analysis(rows + [rows[0]], 'jpeg_50', 0)
    rows[1]['group_id'] = 'wrong'
    with pytest.raises(ValueError, match='metadata'): paired_condition_analysis(rows, 'jpeg_50', 0)


def test_complete_case_differences_report_excluded_failures():
    rows = paired_rows()
    rows[1].update(logit=None, error='decode failed')
    result = paired_condition_analysis(rows, 'jpeg_50', 0, draws=30)
    assert result['available_case_metrics']['baseline']['scored'] == 10
    assert result['available_case_metrics']['jpeg_50']['scored'] == 9
    assert result['paired_total'] == 9 and result['paired_coverage'] == .9
    assert result['paired_class_coverage'] == {'real': .8, 'fake': 1.}
    rows[1].pop('error')
    with pytest.raises(ValueError, match='explicit error'): paired_condition_analysis(rows, 'jpeg_50', 0)


def test_single_group_suppresses_interval():
    rows = paired_rows()[:4]
    result = paired_condition_analysis(rows, 'jpeg_50', 0, draws=25)
    assert result['paired_groups'] == 1
    assert result['auroc_delta_interval'] is None


def test_auroc_matches_pairwise_definition_on_random_ties():
    rng = np.random.default_rng(91)
    for _ in range(30):
        labels = np.array([0]*7 + [1]*9)
        scores = rng.integers(-4, 5, len(labels))
        differences = scores[labels == 1, None] - scores[labels == 0][None, :]
        expected = ((differences > 0) + .5 * (differences == 0)).mean()
        assert logit_metrics(labels, scores)['auroc'] == pytest.approx(expected)


def test_degenerate_resamples_are_disclosed_and_interval_suppressed():
    rows = paired_rows()
    # Only two connected components, each containing a single class. A cluster
    # resample can contain one class only and then has undefined AUROC.
    for row in rows:
        row['group_id'] = row['label']
    result = paired_condition_analysis(rows, 'jpeg_50', 0, draws=100)
    assert 0 < result['bootstrap_valid_draws'] < 95
    assert result['bootstrap_invalid_draws'] > 0
    assert result['auroc_delta_interval'] is None
