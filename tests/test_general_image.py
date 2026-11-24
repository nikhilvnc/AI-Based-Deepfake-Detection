import io
import time

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from backend import main
from backend.probe_review import probe_review


def test_probes_expose_disagreement_without_claiming_confidence():
    result = probe_review(Image.new('RGB', (224,224)), .9, lambda images: [.8,.2,.6,.9])
    assert result['diagnostic_flips'] == 1
    assert result['max_absolute_shift'] == pytest.approx(.7)
    assert result['review_priority'] == 'Elevated'
    assert result['confidence_status'] == 'Uncalibrated'
    assert result['additional_attribution_views'] == 0


def test_stability_is_not_treated_as_confidence():
    result = probe_review(Image.new('RGB', (224,224)), .99, lambda images: [.99]*4)
    assert result['review_priority'] == 'Routine'
    assert 'confidence' not in result
    assert result['confidence_status'] == 'Uncalibrated'


@pytest.mark.parametrize('scores', [[.1], [float('nan')]*4, [-.1]*4])
def test_invalid_probe_output_is_not_presented(scores):
    with pytest.raises(ValueError):
        probe_review(Image.new('RGB',(224,224)), .9, lambda images: scores)


def test_only_worst_probe_gets_extra_map(monkeypatch):
    from backend import probe_review as module
    calls = []
    evidence = {'signed_score_drops': [[.1]*4]*4}
    def explain(image, predict):
        calls.append(image)
        return evidence, {}
    monkeypatch.setattr(module, 'occlusion_evidence', explain)
    result = probe_review(Image.new('RGB',(224,224)), .9, lambda images: [.8,.2,.6,.9], evidence, True)
    assert len(calls) == 1
    assert result['worst_transformation'] == 'JPEG quality 50'
    assert result['worst_map_alignment'] == pytest.approx(1)
    assert result['additional_attribution_views'] == 17


def test_missing_general_model_does_not_use_face_model(monkeypatch):
    monkeypatch.setattr(main.general_detector, 'ready', lambda: False)
    buf=io.BytesIO(); Image.new('RGB',(128,128)).save(buf,'PNG')
    client=TestClient(main.app)
    response=client.post('/api/analyses',data={'analysis_mode':'general'},files={'file':('scene.png',buf.getvalue())})
    assert response.status_code == 503
    assert 'AI-image model' in response.json()['detail']
    assert client.post('/api/analyses',data={'analysis_mode':'invented'},files={'file':('scene.png',buf.getvalue())}).status_code == 422


def test_nonfacial_image_keeps_score_evidence_and_history(monkeypatch):
    monkeypatch.setattr(main.general_detector, 'ready', lambda: True)
    monkeypatch.setattr(main.general_detector, 'predict_many', lambda images: [.8]*len(images))
    monkeypatch.setattr(main, 'find_faces', lambda image: pytest.fail('General mode must not depend on finding faces'))
    buf=io.BytesIO(); Image.new('RGB',(256,128),'green').save(buf,'PNG')
    client=TestClient(main.app)
    response=client.post('/api/analyses',data={'analysis_mode':'general','stability_check':'true'},files={'file':('scene.png',buf.getvalue())})
    assert response.status_code == 202
    job_id=response.json()['id']
    try:
        for _ in range(200):
            job=client.get(f'/api/analyses/{job_id}').json()
            if job['status'] in {'completed','failed'}: break
            time.sleep(.01)
        assert job['status'] == 'completed'
        assert job['result']['score'] == .8
        assert job['result']['faces'] == []
        assert not job['result']['calibrated']
        assert job['result']['robustness']['additional_attribution_views'] == 17
        assert client.get(f'/api/analyses/{job_id}/evidence/0/overlay').status_code == 200
        assert client.get(f'/api/analyses/{job_id}/report.pdf').content.startswith(b'%PDF')
        main.jobs.pop(job_id)
        restored=client.get(f'/api/analyses/{job_id}').json()
        assert restored['result']['analysis_mode'] == 'general'
        assert restored['result']['robustness']['checks'] == job['result']['robustness']['checks']
        assert client.get(f'/api/analyses/{job_id}/evidence/0/overlay').status_code == 200
    finally:
        client.delete(f'/api/analyses/{job_id}')
