import io
import time
import uuid
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import main, video
from backend.media import InvalidMedia


def make_clip(path, count=24, fps=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (96,96))
    assert writer.isOpened()
    for i in range(count):
        writer.write(np.full((96,96,3), i*4 % 256, dtype=np.uint8))
    writer.release()
    return path


def wait_job(client, job_id):
    for _ in range(300):
        result = client.get(f'/api/analyses/{job_id}').json()
        if result['status'] in {'completed','failed'}:
            return result
        time.sleep(.01)
    pytest.fail('Video worker timed out')


def test_sampling_short_and_long_clips():
    assert video.sample_indices(1) == [0]
    assert video.sample_indices(3) == [0,1,2]
    indices = video.sample_indices(300)
    assert len(set(indices)) == 16 and indices[0] == 0 and indices[-1] == 299


def test_real_mp4_decoding_and_timestamps(tmp_path):
    path = make_clip(tmp_path/'clip.mp4')
    info, first = video.inspect_video(path)
    assert first.size == (96,96)
    assert info['duration_seconds'] == 2
    samples = list(video.sampled_frames(path))
    assert len(samples) == 16 and samples[-1][0] == 23
    assert [s[1] for s in samples] == sorted(s[1] for s in samples)
    assert samples[-1][1] == pytest.approx(23/12, abs=.001)


def test_format_and_duration_validation(tmp_path):
    bad = tmp_path/'bad.mp4'
    bad.write_bytes(b'not a video')
    with pytest.raises(InvalidMedia, match='actual MP4'):
        video.inspect_video(bad)
    long = make_clip(tmp_path/'long.mp4', count=31, fps=1)
    with pytest.raises(InvalidMedia, match='30 second'):
        video.inspect_video(long)


def test_video_no_faces_and_cleanup(monkeypatch, tmp_path):
    uploads = tmp_path/'uploads'
    monkeypatch.setattr(main, 'UPLOADS', uploads)
    monkeypatch.setattr(main, 'health', lambda: {'model_ready':True})
    monkeypatch.setattr(main, 'find_faces', lambda image: [])
    path = make_clip(tmp_path/'blank.mp4')
    client = TestClient(main.app)
    response = client.post('/api/videos', files={'file':('blank.mp4',path.read_bytes(),'video/mp4')})
    assert response.status_code == 202
    job_id = response.json()['id']
    job = wait_job(client, job_id)
    assert job['status'] == 'completed'
    assert job['result']['score'] is None and job['result']['scored_frames'] == 0
    assert job['result']['verdict'] == 'Unsupported input'
    assert len(job['result']['frames']) == 16
    assert 'frame_images' not in job
    assert client.get(f'/api/analyses/{job_id}/frames/0').status_code == 200
    assert client.get(f'/api/analyses/{job_id}/frames/999').status_code == 404
    # Worker removes the temporary input even for unsupported results.
    for _ in range(100):
        if not list(uploads.glob('*.mp4')): break
        time.sleep(.01)
    assert not list(uploads.glob('*.mp4'))
    assert client.delete(f'/api/analyses/{job_id}').status_code == 204
    assert client.get(f'/api/analyses/{job_id}/frames/0').status_code == 404


def test_score_aggregation_keeps_unscored_gaps(monkeypatch, tmp_path):
    path = make_clip(tmp_path/'test.mp4', count=3, fps=1)
    info, image = video.inspect_video(path)
    calls = iter([True,False,True])
    monkeypatch.setattr(main, 'find_faces', lambda im: [{'box':[0,0,96,96], 'crop':im}] if next(calls) else [])
    scores = iter([.2,.8])
    monkeypatch.setattr(main.detector, 'predict', lambda im: next(scores))
    monkeypatch.setattr(main.detector, 'predict_many', lambda ims: [.8]*len(ims))
    main.jobs['aggregate-video-test'] = {'status':'queued'}
    main.analyze_video('aggregate-video-test', path, info)
    job = main.jobs.pop('aggregate-video-test')
    assert job['status'] == 'completed'
    result = job['result']
    assert result['score'] == .5 and result['peak_score'] == .8
    assert result['frames'][1]['score'] is None
    assert result['face_coverage'] == 2/3
    assert result['representative_frame']['index'] == 2
    assert not path.exists()


def test_rejected_video_upload_leaves_no_temp_file(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'UPLOADS', tmp_path/'uploads')
    client = TestClient(main.app)
    response = client.post('/api/videos', files={'file':('wrong.mp4', b'not mp4')})
    assert response.status_code == 415
    assert not list((tmp_path/'uploads').glob('*.mp4'))
    assert client.post('/api/videos', files={'file':('wrong.avi', b'not mp4')}).status_code == 415


def test_decode_failure_marks_job_failed_and_removes_temp(monkeypatch, tmp_path):
    path = tmp_path/'invalid.mp4'
    path.write_bytes(b'test')
    def fail(path):
        raise InvalidMedia('Truncated video')
        yield
    monkeypatch.setattr(main,'sampled_frames',fail)
    main.jobs['bad-video-test'] = {'status':'queued'}
    main.analyze_video('bad-video-test',path,{'total_frames':3})
    job = main.jobs.pop('bad-video-test')
    assert job['status'] == 'failed' and 'Truncated' in job['error']
    assert not path.exists()


def test_oversize_upload_and_missing_model_remove_temp(monkeypatch, tmp_path):
    monkeypatch.setattr(main,'UPLOADS',tmp_path/'uploads')
    client = TestClient(main.app)
    monkeypatch.setattr(main,'MAX_VIDEO_BYTES',64)
    assert client.post('/api/videos',files={'file':('large.mp4',b'x'*65)}).status_code == 413
    assert not list((tmp_path/'uploads').glob('*.mp4'))
    monkeypatch.setattr(main,'MAX_VIDEO_BYTES',50*1024*1024)
    monkeypatch.setattr(main,'health',lambda:{'model_ready':False})
    path = make_clip(tmp_path/'valid.mp4')
    assert client.post('/api/videos',files={'file':('valid.mp4',path.read_bytes())}).status_code == 503
    assert not list((tmp_path/'uploads').glob('*.mp4'))


def test_restart_cleanup_only_removes_application_temp_names(monkeypatch, tmp_path):
    monkeypatch.setattr(main,'UPLOADS',tmp_path)
    monkeypatch.setattr(main,'worker',SimpleNamespace(shutdown=lambda wait:None))
    stale = tmp_path/f'veritrace-{uuid.uuid4()}.mp4'
    unrelated = tmp_path/'personal.mp4'
    invalid = tmp_path/'veritrace-not-a-uuid.mp4'
    for path in (stale,unrelated,invalid): path.write_bytes(b'test')
    with TestClient(main.app) as client:
        assert client.get('/api/health').status_code == 200
    assert not stale.exists()
    assert unrelated.exists() and invalid.exists()
