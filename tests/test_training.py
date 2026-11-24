import csv
import json
import hashlib
from argparse import Namespace

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.train_research import train
from research.statistics import select_threshold, detection_metrics


def test_epoch_resume_matches_uninterrupted_training(tmp_path):
    rng=np.random.default_rng(11)
    rows=[]
    for i in range(4):
        Image.fromarray(rng.integers(0,255,(64,64,3),dtype=np.uint8)).save(tmp_path/f'{i}.png')
        Image.new('L',(64,64),255 if i%2 else 0).save(tmp_path/f'{i}-mask.png')
        rows.append([f'{i}.png','fake' if i%2 else 'real','train',str(i),'','fixture','fake' if i%2 else 'real',f'{i}-mask.png'])
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['path','label','split','source_id','identity_id','dataset','method','mask_path'])
        writer.writerows(rows)
    def args(output,epochs,resume=False):
        return Namespace(manifest=manifest,output=output,backbone='cnn',epochs=epochs,batch_size=2,lr=1e-4,
                         seed=42,device='cpu',augment=True,exclude_method='',threads=2,resume=resume)
    resumed=tmp_path/'resumed.pt';full=tmp_path/'full.pt'
    train(args(resumed,1));train(args(resumed,2,True));train(args(full,2))
    a=torch.load(resumed,weights_only=True);b=torch.load(full,weights_only=True)
    assert a['epochs']==2
    assert all(torch.equal(a['state_dict'][k],v) for k,v in b['state_dict'].items())
    assert [r['loss'] for r in a['log']]==[r['loss'] for r in b['log']]
    with pytest.raises(ValueError,match='already exists'):train(args(full,2))
    wrong=args(resumed,3,True);wrong.lr=1e-3
    with pytest.raises(ValueError,match='differs'):train(wrong)


def test_fast_threshold_matches_full_metrics_with_ties():
    y=np.array([0,1,0,1,1,0]);p=np.array([.2,.2,.5,.7,.7,.8])
    candidates=sorted(set([.5,*map(float,p)]),key=lambda t:abs(t-.5))
    expected=max(candidates,key=lambda t:detection_metrics(y,p,t)['f1'] or 0)
    assert select_threshold(y,p)==expected


def test_feature_extraction_resumes_and_rejects_changed_checkpoint(tmp_path,monkeypatch):
    from scripts import extract_research
    manifest=tmp_path/'manifest.csv';manifest.write_text('fixture')
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'checkpoint')
    image_path=tmp_path/'image.png';Image.new('RGB',(80,80),'gray').save(image_path)
    rows=[{'path':str(i),'label':'real','split':'dev','source_id':str(i),'identity_id':'',
           'sha256':str(i),'resolved_path':image_path,'resolved_mask':None} for i in range(3)]
    calls=[]
    class Model:
        def __call__(self,x):
            calls.append(len(x))
            return torch.zeros(len(x)),torch.zeros(len(x),224,224)
    monkeypatch.setattr(extract_research,'load_manifest',lambda path:rows)
    monkeypatch.setattr(extract_research,'load_checkpoint',lambda *args:(Model(),{'train_sources':[],'train_hashes':[],'train_identities':[]}))
    output=tmp_path/'features.json'
    args=Namespace(manifest=manifest,checkpoint=checkpoint,output=output,device='cpu',resume=False)
    extract_research.extract(args)
    complete=json.loads(output.read_text())
    output.unlink()
    partial=output.with_suffix('.partial.json')
    partial.write_text(json.dumps(complete|{'findings':complete['findings'][:2]}))
    calls.clear();args.resume=True
    extract_research.extract(args)
    assert calls==[5]
    assert len(json.loads(output.read_text())['findings'])==3
    assert not partial.exists()
    checkpoint.write_bytes(b'different checkpoint')
    with pytest.raises(ValueError,match='differs'):extract_research.extract(args)
