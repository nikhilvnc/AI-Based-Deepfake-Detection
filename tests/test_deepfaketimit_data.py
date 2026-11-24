from types import SimpleNamespace
import pytest
from research.deepfaketimit_data import center_member, hq_inventory


def member(subject, donor, quality='higher_quality', utterance='sa1'):
    return {'name': f'DeepfakeTIMIT/{quality}/{subject}/{utterance}-video-{donor}.avi', 'size': 100}


def test_pairs_are_joined_across_quality_variants_without_derivative_inflation():
    rows = hq_inventory([member('fadg0', 'fram1'), member('fram1', 'fadg0'),
                         member('fram1', 'faks0', 'lower_quality')])
    assert len(rows) == 2
    assert len({r['group_id'] for r in rows}) == 1
    assert rows[0]['group_id'] == 'deepfaketimit:fadg0-faks0-fram1'


def test_reject_duplicate_and_unsafe_video_names():
    with pytest.raises(ValueError): hq_inventory([member('fadg0', 'fram1')] * 2)
    with pytest.raises(ValueError): hq_inventory([{'name': '../bad.avi', 'size': 5}])


def test_center_is_numeric_with_no_score_based_selection():
    entries = [SimpleNamespace(filename=f'fadg0/video/sa1/{i}.jpg') for i in [10, 2, 1, 20]]
    selected, count = center_member(entries, 'fadg0', 'sa1')
    assert count == 4 and selected.filename.endswith('/10.jpg')
    with pytest.raises(ValueError): center_member(entries, 'fram1', 'sa1')
