import csv
import json
import random
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from research.pilot import augment,epoch_rows
from research.protocol import load_manifest,asset_fingerprint
from scripts.train_augmentation_pilot import train
from scripts.evaluate_augmentation_pilot import dev_comparison


def fixture_manifest(root):
    rows=[];rng=np.random.default_rng(7)
    for i in range(8):
        Image.fromarray(rng.integers(0,256,(64,80,3),dtype=np.uint8)).save(root/f'{i}.png')
        Image.new('L',(80,64),255 if i%2 else 0).save(root/f'{i}-mask.png')
        rows.append(dict(path=f'{i}.png',mask_path=f'{i}-mask.png',label='fake' if i%2 else 'real',
            split='train' if i<4 else 'dev',source_id=str(i),identity_id='',dataset='fixture',method='fixture'))
    path=root/'manifest.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return path


def test_mild_is_deterministic_geometry_preserving_and_order_independent():
    image=Image.fromarray(np.arange(80*64*3,dtype=np.uint8).reshape(64,80,3))
    for recipe in ('fixed','mild'):
        a=random.Random(42);b=random.Random(42)
        for _ in range(30):
            x=augment(image,recipe,a);y=augment(image,recipe,b)
            assert x.size==image.size and np.array_equal(x,y)
    rows=[{'sha256':str(i)} for i in range(20)]
    assert epoch_rows(rows,42,2)==epoch_rows(rows[::-1],42,2)


def test_pilot_epoch_resume_and_asset_mutation(tmp_path):
    manifest=fixture_manifest(tmp_path);a=tmp_path/'a.pt';b=tmp_path/'b.pt'
    train(manifest,a,'mild',epochs=1,batch_size=2,backbone='cnn',threads=2)
    train(manifest,a,'mild',epochs=2,batch_size=2,backbone='cnn',threads=2)
    train(manifest,b,'mild',epochs=2,batch_size=2,backbone='cnn',threads=2)
    x=torch.load(a,weights_only=True);y=torch.load(b,weights_only=True)
    assert all(torch.equal(v,y['state_dict'][k]) for k,v in x['state_dict'].items())
    assert [r['loss'] for r in x['log']]==[r['loss'] for r in y['log']]
    assert x['log'][-1]['development_loss'] is not None
    before=asset_fingerprint(load_manifest(manifest))
    Image.new('L',(80,64),0).save(tmp_path/'1-mask.png')
    assert asset_fingerprint(load_manifest(manifest))!=before
    with pytest.raises(ValueError,match='asset content differs'):
        train(manifest,a,'mild',epochs=3,batch_size=2,backbone='cnn',threads=2)


def test_development_decision_ignores_external_labels():
    rows=[dict(sha256=str(i),split='dev',source_id=str(i),identity_id='',label='fake' if i%2 else 'real',probe_scores=[.1]*5) for i in range(8)]
    a={'findings':rows+[dict(split='test',label='fake')]};b=deepcopy(a)
    for row in b['findings']:
        if row['split']=='dev' and row['label']=='fake':row['probe_scores']=[.9]*5
    criteria=dict(corrupted_dev_balanced_accuracy_gain=.02,clean_dev_fake_recall_max_drop=.02,paired_cluster_ci_lower_gt=0)
    first=dev_comparison(a,b,criteria)
    b['findings'][-1]['label']='real'
    assert dev_comparison(a,b,criteria)==first
    assert first['balanced_accuracy_gain']==.5


def test_finished_features_reject_missing_rows(tmp_path,monkeypatch):
    from scripts import extract_research as e
    from argparse import Namespace
    manifest=fixture_manifest(tmp_path);checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'fixture')
    class Model:
        def __call__(self,x):return torch.zeros(len(x)),torch.zeros(len(x),224,224)
    monkeypatch.setattr(e,'load_checkpoint',lambda *args:(Model(),{'train_sources':[],'train_hashes':[],'train_identities':[]}))
    output=tmp_path/'features.json'
    args=Namespace(manifest=manifest,checkpoint=checkpoint,output=output,device='cpu',resume=False,raw_logits=True)
    e.extract(args);data=json.loads(output.read_text());assert 'logit' in data['findings'][0]
    data['findings'].pop();output.write_text(json.dumps(data));args.resume=True
    with pytest.raises(ValueError,match='Completed features'):e.extract(args)


def test_external_labels_cannot_change_pilot_fit():
    from tests.test_research import feature_fixture
    from scripts.evaluate_augmentation_pilot import evaluate_arm
    data=feature_fixture();data['schema']=2
    for row in data['findings']:row['logit']=float(np.log(row['score']/(1-row['score'])))
    first=evaluate_arm(data)
    for row in data['findings']:
        if row['split']=='test':row['label']='real' if row['label']=='fake' else 'fake'
    second=evaluate_arm(data)
    for key in ('calibrator','threshold','reliability_model','acceptance_threshold'):
        assert first[key]==second[key]


def test_worker_deadline_persists_and_releases_lock(tmp_path):
    import time
    from scripts.run_augmentation_pilot import run
    (tmp_path/'protocol.json').write_text(json.dumps({'budget_seconds':1,'budget_bytes':1_000_000_000}))
    (tmp_path/'budget.json').write_text(json.dumps({'started_unix':time.time()-10}))
    with pytest.raises(TimeoutError,match='budget exhausted'):run(tmp_path)
    assert not (tmp_path/'run.lock').exists()
    assert json.loads((tmp_path/'status.json').read_text())['state']=='budget_exhausted'


def test_worker_reserves_atomic_checkpoint_space(tmp_path):
    from scripts.run_augmentation_pilot import run
    (tmp_path/'protocol.json').write_text(json.dumps({'budget_seconds':5400,'budget_bytes':100}))
    with pytest.raises(RuntimeError,match='storage reserve'):run(tmp_path)
    assert not (tmp_path/'run.lock').exists()
