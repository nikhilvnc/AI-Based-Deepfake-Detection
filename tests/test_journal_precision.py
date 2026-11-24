import numpy as np
import pytest

from research.journal_evaluation import _auc
from research.journal_precision import auc_group_kernel, independent_class_reference, precision_scenarios


def records():
    rows = []
    for group in range(4):
        for label in ('real', 'fake'):
            for seed in (17, 42):
                for condition in ('baseline', 'jpeg_50'):
                    score = (group + 1) * (1 if label == 'fake' else -1)
                    if condition == 'jpeg_50' and seed == 42: score = -score
                    rows.append(dict(sample_id=f'{group}-{label}', asset_sha256=f'{group}-{label}',
                        group_id=str(group), label=label, seed=seed, condition=condition,
                        logit=score, model_id='fixture', domain='dev'))
    return rows


def test_weighted_kernel_matches_explicit_whole_group_repeats_with_ties():
    y = np.array([1, 0, 1, 0, 0, 1], dtype=bool)
    scores = np.array([1., 1., 0., -1., 2., 2.])
    groups = np.array([0, 0, 1, 1, 2, 2])
    kernel, p, n = auc_group_kernel(y, scores, groups, 3)
    for weights in (np.array([1, 3, 2]), np.array([0, 2, 1]), np.array([5, 0, 0])):
        ix = np.repeat(np.arange(len(y)), weights[groups])
        actual = weights @ kernel @ weights / ((weights @ p) * (weights @ n))
        assert actual == pytest.approx(_auc(y[ix], scores[ix]))


def test_precision_counts_groups_and_keeps_seed_pairing():
    result = precision_scenarios(records(), 'jpeg_50', {17: 0, 42: 0}, [4, 70], draws=100)
    assert result['observed_groups'] == 4 and result['observed_paired_images'] == 8
    assert result['observed_mean_delta'] == -.5
    assert not result['scenarios'][0]['extrapolation']
    assert result['scenarios'][1]['extrapolation']
    for row in result['scenarios']:
        assert row['widths_by_family_size']['1']['central_bounds'] == [-.5, -.5]
    assert result == precision_scenarios(list(reversed(records())), 'jpeg_50', {42: 0, 17: 0}, [4, 70], draws=100)


def test_precision_preserves_explicit_failure_coverage():
    rows = records(); rows[0].update(logit=None, error='decode failure')
    result = precision_scenarios(rows, 'jpeg_50', {17: 0, 42: 0}, [4], draws=100)
    assert result['paired_coverage'] == 7 / 8
    assert result['paired_class_coverage']['real'] == .75


def test_reference_is_independent_units_not_crops():
    assert independent_class_reference() == 385
    with pytest.raises(ValueError): independent_class_reference(0)


def test_precision_rejects_conflicting_pair_metadata():
    rows = records(); rows[0]['group_id'] = 'changed'
    with pytest.raises(ValueError): precision_scenarios(rows, 'jpeg_50', {17: 0, 42: 0}, [4], draws=100)
