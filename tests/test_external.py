from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.reliability import FEATURE_SETS
from scripts.prepare_swappir import parse_fake, select_pairs
from scripts.evaluate_external import evaluate_external


def test_pair_selection_links_targets_and_is_order_independent():
    real = [SimpleNamespace(filename='real/A_0001_GPEN.jpg'), SimpleNamespace(filename='real/B_0002_GPEN.jpg')]
    fake = [SimpleNamespace(filename='fake/male_C_0003_TO_A_0001_GPEN.jpg'),
            SimpleNamespace(filename='fake/female_D_0001_TO_B_0002_GPEN.jpg')]
    a = select_pairs(real, fake, 2)
    b = select_pairs(real[::-1], fake[::-1], 2)
    assert a == b
    assert {r.filename for r, _, _, _ in a} == {r.filename for r in real}
    assert parse_fake(fake[0].filename) == ('C_0003', 'A_0001')
    with pytest.raises(ValueError):
        parse_fake('unexpected.jpg')


def test_external_uses_frozen_policy_and_rejects_overlap():
    fields = FEATURE_SETS['evidence_stability']
    rows = [dict(label=label, split='test', sha256=str(i), source_id=str(i), identity_id='',
        score=score, features={f: .1 for f in fields}) for i, (label, score) in
        enumerate([('real', .1), ('fake', .9)])]
    data = dict(checkpoint_sha256='checkpoint', manifest_sha256='external', findings=rows)
    source = dict(checkpoint_sha256='checkpoint', manifest_sha256='source', findings=[])
    fitted = dict(checkpoint_sha256='checkpoint', manifest_sha256='source', threshold=.95,
        calibrator=dict(mean=[0], scale=[1], weights=[0, 1]), ablations={})
    for name, fs in FEATURE_SETS.items():
        fitted['ablations'][name] = dict(features=fs, acceptance_threshold=.9,
            model=dict(mean=[0]*len(fs), scale=[1]*len(fs), weights=[0]*(len(fs)+1)))
    before = deepcopy(fitted)
    result = evaluate_external(data, fitted, source)
    assert fitted == before
    assert result['raw']['tp'] == 1 and result['calibrated']['tp'] == 0
    assert result['calibrated']['threshold'] == .95
    assert result['ablations']['evidence_stability']['accepted'] == 0
    source['findings'] = [dict(sha256='0')]
    with pytest.raises(ValueError, match='overlapping'):
        evaluate_external(data, fitted, source)
    source['findings'] = []
    data['checkpoint_sha256'] = 'different'
    with pytest.raises(ValueError, match='Checkpoint'):
        evaluate_external(data, fitted, source)
