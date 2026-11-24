import numpy as np
import pytest

from research.journal_evaluation import logit_metrics
from research.journal_multiseed import paired_multiseed
from scripts.verify_journal_final_results import compare, independent_metrics, independent_primary


@pytest.mark.parametrize('scores', [[0., 0., 2., -1., None], [None]*5, [2., 1., 3., 0., 5.]])
def test_independent_metrics_ties_failures_and_threshold(scores):
    labels = ['real', 'fake', 'fake', 'real', 'fake']
    rows = [dict(label=y, logit=s) for y, s in zip(labels, scores)]
    compare(logit_metrics([y == 'fake' for y in labels], scores, 0.), independent_metrics(rows, 0.), 'fixture')


def test_histogram_bootstrap_matches_repeated_groups_with_unequal_classes():
    rng = np.random.default_rng(12); rows = []
    for group, count in enumerate([2, 3, 4, 5]):
        for image in range(count):
            label = 'fake' if (image+group)%3 else 'real'
            for seed in [17, 42, 73]:
                for condition in ['baseline', 'jpeg_50']:
                    rows.append(dict(sample_id=f'{group}-{image}', group_id=str(group), label=label,
                        asset_sha256=f'{group}-{image}', model_id='fixture', domain='fixture',
                        seed=seed, condition=condition, logit=float(rng.integers(-2, 3)), error=None))
    reference = paired_multiseed(rows, 'jpeg_50', {s: 0. for s in [17,42,73]}, draws=200, seed=9, family_size=12)
    checked = independent_primary(rows, [17,42,73], ['baseline','jpeg_50'], ['jpeg_50'], 200, 9, 12)
    compare(reference, checked['jpeg_50'], 'paired')


def test_comparison_rejects_wrong_number():
    with pytest.raises(ValueError): compare({'auroc': .5}, {'auroc': .51}, 'fixture')
