import torch
from scripts.run_multidomain_transfer import partition,fit
from research.protocol import independent_groups

def test_partition_preserves_donor_target_components():
    rows=[]
    for i in range(30):
        for label in ('real','fake'):
            rows.append(dict(label=label,sha256=f'{i}-{label}',source_id=f'a{i}|b{i}',identity_id=f'person{i}'))
    parts=partition(rows)
    by_group={}
    for row,g in zip(parts,independent_groups(parts)):
        by_group.setdefault(g,set()).add(row['split'])
    assert all(len(s)==1 for s in by_group.values())
    assert parts==partition(rows)
    assert {r['split'] for r in parts}=={'train','dev','test'}

def test_linear_fit_learns_within_each_domain():
    torch.set_num_threads(1)
    x=torch.tensor([[-1.,-5.],[1.,-5.],[-1.,5.],[1.,5.]])
    y=torch.tensor([0.,1.,0.,1.])
    head,mean,scale=fit(x,y,['a','a','b','b'])
    assert torch.equal((head((x-mean)/scale).squeeze(1)>0),y.bool())
