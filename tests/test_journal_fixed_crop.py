import numpy as np
import pytest
from research.journal_fixed_crop import original_face_box


def face(x=100, y=80, w=100, h=120, score=.95):
    return [x, y, w, h] + [0.] * 10 + [score]


def test_shared_geometry_margin_and_edge_clipping():
    result, error = original_face_box([face()], 512, 384)
    assert not error and result['box'] == [80, 56, 220, 224]
    result, error = original_face_box([face(1, 2)], 110, 130)
    assert not error and result['box'] == [0, 0, 110, 130]


@pytest.mark.parametrize('faces,reason', [(None, 'no_qualifying_original_face'),
    ([face(score=.89)], 'no_qualifying_original_face'),
    ([face(w=39)], 'no_qualifying_original_face'),
    ([face(), face(x=250)], 'multiple_original_faces')])
def test_ambiguous_or_unqualified_faces_have_no_fallback(faces, reason):
    result, error = original_face_box(faces, 512, 384)
    assert result is None and error == reason


def test_malformed_detector_output_is_rejected():
    with pytest.raises(ValueError): original_face_box([[0] * 4], 512, 384)
    with pytest.raises(ValueError): original_face_box([face(score=np.nan)], 512, 384)
