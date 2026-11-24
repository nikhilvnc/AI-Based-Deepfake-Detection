import pytest
from scripts.audit_journal_holdout_metadata import audit


def test_source_video_links_merge_pair_groups_across_splits():
    result = audit({'train': [['000', '001']], 'test': [['002', '003']]},
                   {'000': 'videoA 0', '001': 'videoB 0', '002': 'videoA 1', '003': 'videoC 0'})
    assert len(result['components']) == 1
    assert result['inventory']['test']['components_shared_with_other_official_splits'] == 1
    assert result['components'][0]['sequence_ids'] == ['000', '001', '002', '003']
    assert not result['known_identity_metadata_available']


def test_independent_pairs_keep_separate_components():
    result = audit({'test': [['000', '001'], ['002', '003']]},
                   {str(i).zfill(3): f'video{i} 0' for i in range(4)})
    assert result['inventory']['test']['connected_components_after_source_video_linkage'] == 2


def test_duplicate_sequence_is_rejected():
    with pytest.raises(ValueError):
        audit({'test': [['0', '1'], ['0', '2']]}, {'0': 'A 0', '1': 'B 0', '2': 'C 0'})
