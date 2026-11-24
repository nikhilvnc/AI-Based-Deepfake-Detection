from types import SimpleNamespace
import pytest
from scripts.validate_unseen_roop import choose

def test_unseen_selection_excludes_all_prior_and_reused_identities():
    real=[SimpleNamespace(filename=f'real/Target{i}_0001_GPEN.jpg') for i in range(8)]
    fake=[SimpleNamespace(filename=f'fake/male_Donor{i}_0001_TO_Target{i}_0001_GPEN.jpg') for i in range(8)]
    pairs=choose(real,fake,{'Donor0','Target1'},count=5)
    ids=[]
    for _,_,donor,target in pairs:ids.extend([donor.rsplit('_',1)[0],target.rsplit('_',1)[0]])
    assert not set(ids)&{'Donor0','Target1'}
    assert len(ids)==len(set(ids))
    assert pairs==choose(real,fake,{'Donor0','Target1'},count=5)
    with pytest.raises(ValueError,match='Insufficient'):choose(real,fake,{'Donor0','Target1'},count=7)

def test_offline_completion_rejects_changed_selection_or_prior_identity():
    from scripts.evaluate_cached_roop import verify
    selection=[dict(real=f'r{i}',fake=f'f{i}',donor=f'D{i}_0001',target=f'T{i}_0001') for i in range(100)]
    rows=[]
    for i,s in enumerate(selection):
        for label in ('real','fake'):
            rows.append(dict(original_file=s[label],label=label,split='test',sha256=str(len(rows)),original_sha256=str(len(rows)),
                identity_id=f'lfw:T{i}' if label=='real' else f'lfw:D{i}|lfw:T{i}',
                source_id=f'lfw:T{i}_0001' if label=='real' else f'lfw:D{i}_0001|lfw:T{i}_0001'))
    verify(rows,{'selection':selection},[{'identity_id':'lfw:Unrelated'}])
    with pytest.raises(ValueError,match='mismatch'):verify(rows,{'selection':selection},[{'identity_id':'lfw:D0'}])
    rows[0]['label']='fake'
    with pytest.raises(ValueError,match='mismatch'):verify(rows,{'selection':selection},[{'identity_id':'lfw:Unrelated'}])
