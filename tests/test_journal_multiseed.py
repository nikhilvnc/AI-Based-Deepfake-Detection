import copy
import numpy as np
import pytest

from research.journal_multiseed import paired_multiseed
from scripts.run_journal_development_matrix import select_development_groups


def fixture():
    records=[]
    for group in range(4):
        for label in ('real','fake'):
            for seed in (17,42,73):
                for condition in ('baseline','jpeg_50'):
                    score=(group+1)*(1 if label=='fake' else -1)
                    if condition=='jpeg_50' and seed!=17: score=-score
                    records.append(dict(sample_id=f'{group}-{label}',asset_sha256=f'{group}-{label}',
                        group_id=f'g{group}',label=label,seed=seed,condition=condition,logit=score,
                        model_id='fixture',domain='fixture'))
    return records


def test_shared_group_bootstrap_averages_seed_deltas_not_seed_samples():
    result=paired_multiseed(fixture(),'jpeg_50',{17:0,42:0,73:0},draws=50,family_size=6)
    assert result['paired_samples']==8 and result['paired_groups']==4
    assert result['mean_auroc_delta']==pytest.approx(-2/3)
    assert result['seed_delta_sd']==pytest.approx(np.std([0,-1,-1],ddof=1))
    assert result['pointwise_95_interval']==pytest.approx([-2/3,-2/3])
    assert result==paired_multiseed(list(reversed(fixture())),'jpeg_50',{73:0,42:0,17:0},draws=50,family_size=6)


def test_seed_failures_use_common_sample_set_and_disclose_class_coverage():
    rows=fixture(); rows[0].update(logit=None,error='fixture failure')
    result=paired_multiseed(rows,'jpeg_50',{17:0,42:0,73:0},draws=50)
    assert result['paired_samples']==7 and result['paired_coverage']==7/8
    assert result['paired_class_coverage']=={'real':.75,'fake':1.}


@pytest.mark.parametrize('mutation', ['missing','duplicate','label','asset','seed','domain'])
def test_multiseed_rejects_invalid_pairing(mutation):
    rows=copy.deepcopy(fixture())
    if mutation=='missing': rows.pop()
    elif mutation=='duplicate': rows.append(rows[0])
    elif mutation=='label': rows[0]['label']='fake'
    elif mutation=='asset': rows[0]['asset_sha256']='changed'
    elif mutation=='seed': rows[0]['seed']=9
    elif mutation=='domain': rows[0]['domain']='external'
    with pytest.raises(ValueError): paired_multiseed(rows,'jpeg_50',{17:0,42:0,73:0},draws=20)


def test_development_selection_preserves_groups_and_ignores_other_splits():
    rows=[]
    for group in range(6):
        for label in ('real','fake'):
            rows.append(dict(split='dev',group_id=str(group),label=label,sha256=f'{group}-{label}'))
    rows.append(dict(split='test',group_id='test',label='fake',sha256='excluded'))
    a=select_development_groups(rows,3)
    assert len(a)==6 and len({r['group_id'] for r in a})==3
    assert a==select_development_groups(list(reversed(rows)),3)
    assert all(r['split']=='dev' for r in a)
