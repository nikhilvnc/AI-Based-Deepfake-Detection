import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.media import InvalidMedia, decode_image

client = TestClient(main.app)


def image_bytes(fmt="PNG", size=(128, 128)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, fmt)
    return buf.getvalue()


def test_content_is_checked_not_filename():
    response = client.post('/api/analyses', files={'file': ('photo.jpg', b'not an image', 'image/jpeg')})
    assert response.status_code == 415


def test_empty_and_oversize_uploads():
    assert client.post('/api/analyses', files={'file': ('empty.png', b'')}).status_code == 415
    response = client.post('/api/analyses', files={'file': ('large.png', b'x'*(main.MAX_BYTES+1))})
    assert response.status_code == 413


@pytest.mark.parametrize('fmt', ['JPEG', 'PNG', 'WEBP'])
def test_supported_decoders(fmt):
    assert decode_image(image_bytes(fmt)).size == (128, 128)


def test_gif_and_tiny_images_rejected():
    for payload in (image_bytes('GIF'), image_bytes(size=(10, 10))):
        with pytest.raises(InvalidMedia):
            decode_image(payload)


def test_missing_checkpoint_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'MODEL_DIR', tmp_path)
    response = client.post('/api/analyses', files={'file': ('face.png', image_bytes())})
    assert response.status_code == 503


def test_no_face_has_no_invented_score(monkeypatch):
    monkeypatch.setattr(main, 'health', lambda: {'model_ready': True})
    monkeypatch.setattr(main, 'find_faces', lambda image: [])
    response = client.post('/api/analyses', files={'file': ('../../photo.png', image_bytes())})
    assert response.status_code == 202
    job_id = response.json()['id']
    for _ in range(100):
        job = client.get(f'/api/analyses/{job_id}').json()
        if job['status'] == 'completed':
            break
        time.sleep(.01)
    assert job['result']['score'] is None
    assert job['result']['verdict'] == 'Unsupported input'
    assert job['filename'] == 'photo.png'
    assert 'preview' not in job
    assert client.get(f'/api/analyses/{job_id}/preview').headers['content-type'] == 'image/jpeg'
    assert client.delete(f'/api/analyses/{job_id}').status_code == 204
    assert client.get(f'/api/analyses/{job_id}').status_code == 404


def test_inference_error_does_not_become_a_score(monkeypatch):
    monkeypatch.setattr(main, 'find_faces', lambda image: [{'crop': image}])
    def fail(image):
        raise RuntimeError('test inference failure')
    monkeypatch.setattr(main.detector, 'predict', fail)
    job_id = 'failure-test'
    main.jobs[job_id] = {'status': 'queued'}
    main.analyze(job_id, Image.new('RGB', (128, 128)))
    assert main.jobs[job_id]['status'] == 'failed'
    assert 'result' not in main.jobs[job_id]
    del main.jobs[job_id]
