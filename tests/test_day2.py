import csv
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.evidence import occlusion_evidence
from backend.media import quality_indicators
from scripts.evaluate import load_manifest, metrics
from tests.test_api import image_bytes


def test_occlusion_identifies_score_support_and_preserves_sign():
    pixels = np.zeros((224, 224, 3), dtype=np.uint8)
    pixels[:56, :56] = 255
    def predictor(images):
        return [float(np.asarray(im)[:56, :56].mean()/255) for im in images]
    metadata, assets = occlusion_evidence(Image.fromarray(pixels), predictor)
    assert metadata['has_visible_support']
    assert metadata['strongest_region'] == {'row': 1, 'column': 1}
    assert metadata['signed_score_drops'][0][0] > .9
    assert metadata['signed_score_drops'][3][3] == 0
    assert set(assets) == {'original', 'overlay'}


def test_flat_or_negative_effects_do_not_create_false_heat():
    crop = Image.new('RGB', (224, 224), 'gray')
    metadata, assets = occlusion_evidence(crop, lambda images: [.4]*len(images))
    assert metadata['has_visible_support'] is False
    assert metadata['strongest_region'] is None
    assert assets['original'] == assets['overlay']


def test_quality_flags_explain_small_dark_smooth_input():
    quality = quality_indicators(Image.new('RGB', (80, 80), 'black'), [0, 0, 60, 60])
    assert len(quality['warnings']) == 3
    assert quality['sharpness_224'] == 0
    assert quality['dark_fraction'] == 1


def test_metrics_ties_and_unscored_inputs_are_counted():
    report = metrics([{'label':'real','score':.5}, {'label':'fake','score':.5}, {'label':'fake','score':None}])
    assert report['auroc'] == .5
    assert report['coverage'] == 2/3
    assert report['fp'] == 1 and report['tp'] == 1
    assert report['unsupported_or_failed'] == 1
    assert metrics([])['auroc'] is None


@pytest.mark.parametrize('same_source,same_content', [(True,False), (False,True)])
def test_evaluation_manifest_rejects_leakage(tmp_path, same_source, same_content):
    (tmp_path/'a.png').write_bytes(b'a')
    (tmp_path/'b.png').write_bytes(b'a' if same_content else b'b')
    manifest = tmp_path/'samples.csv'
    with manifest.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['path','label','split','source_id'])
        writer.writerow(['a.png','real','dev','source-a'])
        writer.writerow(['b.png','fake','test','source-a' if same_source else 'source-b'])
    with pytest.raises(ValueError, match='leakage|Duplicate file content'):
        load_manifest(manifest)


def test_completed_evidence_is_private_binary_and_deleted_with_job(monkeypatch):
    monkeypatch.setattr(main, 'health', lambda: {'model_ready':True})
    monkeypatch.setattr(main, 'find_faces', lambda image: [{'crop':image, 'box':[0,0,128,128], 'small_face':False}])
    monkeypatch.setattr(main.detector, 'predict', lambda image: .4)
    monkeypatch.setattr(main.detector, 'predict_many', lambda images: [.4]*len(images))
    client = TestClient(main.app)
    job_id = client.post('/api/analyses', files={'file':('face.png',image_bytes())}).json()['id']
    for _ in range(100):
        job = client.get(f'/api/analyses/{job_id}').json()
        if job['status'] == 'completed': break
        time.sleep(.01)
    assert job['result']['faces'][0]['quality']['face_width'] == 128
    assert 'evidence_images' not in job
    base = f'/api/analyses/{job_id}/evidence/0'
    assert client.get(f'{base}/overlay').headers['content-type'] == 'image/jpeg'
    assert client.get(f'{base}/invalid').status_code == 404
    assert client.delete(f'/api/analyses/{job_id}').status_code == 204
    assert client.get(f'{base}/overlay').status_code == 404


def test_attribution_failure_preserves_successful_detection(monkeypatch):
    monkeypatch.setattr(main, 'find_faces', lambda image: [{'crop':image, 'box':[0,0,128,128]}])
    monkeypatch.setattr(main.detector, 'predict', lambda image: .7)
    def fail(*args): raise RuntimeError('test attribution error')
    monkeypatch.setattr(main, 'occlusion_evidence', fail)
    main.jobs['evidence-error-test'] = {'status':'queued'}
    main.analyze('evidence-error-test', Image.new('RGB', (128,128)))
    job = main.jobs.pop('evidence-error-test')
    assert job['status'] == 'completed'
    assert job['result']['score'] == .7
    assert 'error' in job['result']['faces'][0]['evidence']
