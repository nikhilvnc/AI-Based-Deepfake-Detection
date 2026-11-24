import io
import time

from PIL import Image
from fastapi.testclient import TestClient

from backend import main
from backend.media import decode_image
from backend import video
from backend.media import InvalidMedia
import numpy as np
import pytest


def test_multipart_limit_keeps_413_status():
    client = TestClient(main.app)
    response = client.post('/api/analyses',files={'file':('huge.png',b'x'*(main.MAX_BYTES+128*1024))})
    assert response.status_code == 413
    assert 'limit' in response.json()['detail']


def test_hidden_rgb_in_transparent_pixels_does_not_reach_classifier():
    for hidden_rgb in [(0,0,0),(255,0,0)]:
        image = Image.new('RGBA',(128,128),(*hidden_rgb,0))
        buffer = io.BytesIO(); image.save(buffer,'PNG')
        decoded = decode_image(buffer.getvalue())
        assert decoded.getpixel((64,64)) == (255,255,255)


def test_missing_preview_returns_404_instead_of_server_error():
    job_id = 'missing-preview-test'
    main.jobs[job_id] = {'id':job_id,'status':'failed','created_monotonic':time.monotonic()}
    try:
        assert TestClient(main.app).get(f'/api/analyses/{job_id}/preview').status_code == 404
    finally:
        main.jobs.pop(job_id)


def test_inconsistent_video_timing_is_not_shown_as_an_ordered_timeline(monkeypatch):
    class FakeCapture:
        index = 0
        def read(self):
            self.index += 1
            return True,np.zeros((96,96,3),dtype=np.uint8)
        def get(self,prop): return [0,0,50][self.index-1]
        def release(self): pass
    monkeypatch.setattr(video,'capture',lambda path:FakeCapture())
    monkeypatch.setattr(video,'metadata',lambda cap:{'fps':10,'total_frames':3})
    with pytest.raises(InvalidMedia,match='timestamps are inconsistent'):
        list(video.sampled_frames('test.mp4'))
