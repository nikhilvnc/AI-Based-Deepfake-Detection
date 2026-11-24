import io
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from PIL import Image
from fastapi.testclient import TestClient

from backend import main,unified
from backend.face_features import valid_landmarks,detect_subjects
from backend.general_detector import GeneralDetector


def test_screening_requires_consistency_and_does_not_claim_calibration():
    real=unified.decide([.03,.04,.07,.08,.06],[.1,.1])
    assert real['verdict']=='REAL' and real['confidence']==pytest.approx(.9)
    assert not real['calibrated'] and not real['thresholds_validated']
    generated=unified.decide([.96,.98,.95],[.1,.1])
    assert generated['verdict']=='FAKE' and generated['media_assessment']=='Likely AI-generated'
    swapped=unified.decide([.03,.04],[.96,.99])
    assert swapped['verdict']=='FAKE' and swapped['media_assessment']=='Likely edited facial deepfake'
    ambiguous=unified.decide([.96,.99],[.99,.98])
    assert ambiguous['media_assessment']=='AI-generated or edited deepfake'
    unstable=unified.decide([.99,.1,.5],[.08,.1])
    assert unstable['verdict']=='INCONCLUSIVE' and unstable['media_assessment']=='Undetermined'
    assert 'not confidence in the INCONCLUSIVE' in unstable['confidence_note']
    assert unified.decide([.01],blocked=['Insufficient detail'])['verdict']=='INCONCLUSIVE'


@pytest.mark.parametrize('values',[[],[float('nan')],[1.1],[-.2]])
def test_invalid_scores_are_not_verdicts(values):
    with pytest.raises(ValueError):unified.decide(values)


def test_invalid_anatomy_is_not_drawn_as_features():
    box=[0,0,100,100]
    points=np.array([[25,30],[75,30],[50,50],[30,75],[70,75]])
    assert valid_landmarks(box,points)
    assert not valid_landmarks(box,points[::-1])
    assert not valid_landmarks(box,points+200)
    assert not valid_landmarks(box,np.full((5,2),np.nan))


def test_siglip_gradcam_uses_all_patch_tokens_and_removes_hook():
    layer=nn.Identity()
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens=nn.Parameter(torch.arange(8,dtype=torch.float32).reshape(1,4,2))
            self.vision_model=SimpleNamespace(encoder=SimpleNamespace(layers=[SimpleNamespace(layer_norm1=layer)]))
        def forward(self,**kwargs):
            value=layer(self.tokens).sum((1,2))
            return SimpleNamespace(logits=torch.stack([value,-value],dim=1))
    detector=GeneralDetector();detector.model=Model();detector.processor=lambda **kwargs:{}
    detector.predict_many=lambda images:[.9]*len(images)
    heat=detector.gradcam(Image.new('RGB',(224,224)))
    assert heat.shape==(2,2) and heat[0,0]<heat[1,1] and heat.max()==1
    assert not layer._forward_hooks and detector.model.tokens.grad is None


def stub_models(monkeypatch):
    monkeypatch.setattr(main,'health',lambda:{'model_ready':True,'unified_ready':True})
    monkeypatch.setattr(unified.general_detector,'predict_many',lambda images:[.98]*len(images))
    monkeypatch.setattr(unified.general_detector,'gradcam',lambda image:np.ones((14,14),dtype=np.float32))
    monkeypatch.setattr(unified,'detect_subjects',lambda image:([],[]))


def test_auto_image_has_four_fields_and_real_heatmap_assets(monkeypatch):
    stub_models(monkeypatch)
    buf=io.BytesIO();Image.new('RGB',(180,120),'gray').save(buf,'PNG')
    client=TestClient(main.app)
    response=client.post('/api/analyses',data={'analysis_mode':'auto'},files={'file':('scene.png',buf.getvalue())})
    assert response.status_code==202
    job_id=response.json()['id']
    try:
        for _ in range(200):
            job=client.get(f'/api/analyses/{job_id}').json()
            if job['status'] in {'completed','failed'}:break
            time.sleep(.01)
        assert job['status']=='completed'
        result=job['result']
        assert result['verdict']=='FAKE' and result['media_assessment']=='Likely AI-generated'
        assert result['confidence']==pytest.approx(.98) and result['reason']
        assert result['faces']==[] and result['subjects']==[]
        assert result['image_gradcam']['method']=='siglip_gradcam'
        assert client.get(f'/api/analyses/{job_id}/evidence/99/gradcam').status_code==200
        assert client.get(f'/api/analyses/{job_id}/report.pdf').content.startswith(b'%PDF')
        main.jobs.pop(job_id)
        assert client.get(f'/api/analyses/{job_id}').json()['result']['confidence']==result['confidence']
    finally:client.delete(f'/api/analyses/{job_id}')


def test_auto_video_uses_whole_frames_and_cleans_input(monkeypatch,tmp_path):
    stub_models(monkeypatch)
    path=tmp_path/'input.mp4';path.write_bytes(b'test')
    image=Image.new('RGB',(180,120),'gray')
    monkeypatch.setattr(main,'sampled_frames',lambda path:iter([(0,0.,'decoder',image),(9,.9,'decoder',image)]))
    job_id='unified-video-test'
    main.jobs[job_id]={'id':job_id,'status':'queued','created_monotonic':time.monotonic()}
    try:
        main.analyze_video_auto(job_id,path,{'total_frames':10,'fps':10,'duration_seconds':1.,'width':180,'height':120})
        result=main.jobs[job_id]['result']
        assert result['verdict']=='FAKE' and result['media_type']=='video'
        assert result['scored_frames']==2 and result['face_frames']==0
        assert all(f['general_score']==.98 for f in result['frames'])
        assert result['image_gradcam']['method']=='siglip_gradcam'
        assert not path.exists()
    finally:main.jobs.pop(job_id,None)
