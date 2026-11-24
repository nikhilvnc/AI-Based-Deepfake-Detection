from copy import deepcopy
import pytest
from scripts.compare_external_models import paired_comparison


def test_pairing_uses_hashes_and_rejects_mismatched_metadata():
    first = {'findings': [dict(sha256=str(i), label='fake' if i%2 else 'real',
        score=.1, split='test', source_id=str(i//2), identity_id='') for i in range(4)]}
    second = deepcopy(first)
    second['findings'].reverse()
    for row in second['findings']:
        row['score'] = .9 if row['label']=='fake' else .1
    result = paired_comparison(first, second)
    assert result['accuracy_difference_second_minus_first']==.5
    assert result['first_wrong_second_correct']==2
    assert result['first_correct_second_wrong']==0
    assert result['paired_group_bootstrap_95ci']==[.5, .5]
    second['findings'][0]['source_id']='changed'
    with pytest.raises(ValueError, match='metadata'):
        paired_comparison(first, second)


def test_comparison_rejects_missing_or_duplicate_predictions():
    row = dict(sha256='a', label='real', score=.1, split='test', source_id='a', identity_id='')
    with pytest.raises(ValueError, match='same unique'):
        paired_comparison({'findings':[row]}, {'findings':[]})
    with pytest.raises(ValueError, match='same unique'):
        paired_comparison({'findings':[row,row]}, {'findings':[row]})
