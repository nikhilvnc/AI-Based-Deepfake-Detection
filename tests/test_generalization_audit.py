import io
from argparse import Namespace
import numpy as np
import pytest
import torch
from PIL import Image
from backend.media import decode_image
from research.model import pixels
from research.statistics import detection_metrics
from scripts.audit_generalization import metrics


def test_rgb_scale_and_decode_tensor_parity():
    image=Image.new('RGB',(80,120),(255,0,128))
    stream=io.BytesIO();image.save(stream,'PNG')
    direct=pixels(image);decoded=pixels(decode_image(stream.getvalue()))
    assert torch.equal(direct,decoded)
    assert direct.shape==(3,224,224)
    assert torch.allclose(direct[:,0,0],torch.tensor([1.,-1.,128/127.5-1]),atol=1e-7)


def test_positive_logit_is_fake_and_class_metrics_are_consistent():
    p=torch.sigmoid(torch.tensor([-4.,4.,-3.,3.])).numpy()
    m=metrics([0,1,0,1],p,.5,['a','b','c','d'])
    assert (m['tp'],m['fp'],m['tn'],m['fn'])==(2,0,2,0)
    assert m['fake_recall']==m['real_recall']==m['balanced_accuracy']==1


def test_all_real_predictions_do_not_disguise_missing_fake_class():
    m=metrics([0,1,0,1],[.01,.02,.03,.04],.5,['a','a','b','b'])
    assert m['fake_precision'] is None
    assert m['fake_recall']==0 and m['real_recall']==1
    assert m['balanced_accuracy']==.5 and m['fn']==2


def test_probability_clipping_can_destroy_auc_ranking():
    p=np.array([1e-12,2e-12,3e-12,4e-12])
    y=[0,0,1,1]
    assert detection_metrics(y,p)['auroc']==1
    assert detection_metrics(y,np.clip(p,1e-6,1-1e-6))['auroc']==.5


def test_checkpoint_composite_source_overlap_must_be_rejected(tmp_path,monkeypatch):
    from scripts import extract_research as script
    manifest=tmp_path/'manifest.csv';manifest.write_text('fixture')
    checkpoint=tmp_path/'checkpoint.pt';checkpoint.write_bytes(b'fixture')
    image=tmp_path/'im.png';Image.new('RGB',(80,80),'gray').save(image)
    row=dict(path='im.png',label='real',split='test',source_id='b|c',identity_id='',
             sha256='new',resolved_path=image,resolved_mask=None)
    class Model:
        def __call__(self,x):return torch.zeros(len(x)),torch.zeros(len(x),224,224)
    monkeypatch.setattr(script,'load_manifest',lambda _: [row])
    monkeypatch.setattr(script,'load_checkpoint',lambda *args:(Model(),{'train_sources':['a|b'],'train_hashes':[],'train_identities':[]}))
    args=Namespace(manifest=manifest,checkpoint=checkpoint,output=tmp_path/'features.json',device='cpu',resume=False)
    with pytest.raises(ValueError,match='overlap'):
        script.extract(args)
