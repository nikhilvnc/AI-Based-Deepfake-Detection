import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.evidence import jpeg
from backend.history import History
from backend.reports import build_report
from backend.stability import check_stability, positive_cosine
from tests.test_api import image_bytes


def record(job_id='saved-test', score=.3):
    blob = jpeg(Image.new('RGB',(224,224),'gray'))
    return {'id':job_id,'filename':'portrait <&> report.jpg','status':'completed','created_at':'2026-10-29T12:00:00+00:00',
            'completed_at':'2026-10-29T12:00:01+00:00','input_sha256':'a'*64,'app_version':'0.4.0',
            'preview':blob,'frame_images':{0:blob},'evidence_images':{0:{'original':blob,'overlay':blob}},
            'result':{'media_type':'image','score':score,'faces':[],'model_id':'baseline/model',
                      'revision':'b'*40,'device':'cpu','verdict':'Inconclusive','elapsed_seconds':1,
                      'reason':'Unvalidated score','limitations':['Research baseline']}}


def test_history_roundtrip_reopen_and_cascade_delete(tmp_path):
    path = tmp_path/'history.sqlite3'
    writer = History(path)
    original = record()
    writer.save(original)
    reader = History(path)
    loaded = reader.load(original['id'])
    assert loaded['preview'] == original['preview']
    assert loaded['frame_images'][0] == original['preview']
    assert loaded['evidence_images'][0]['overlay'] == original['preview']
    assert loaded['saved'] is True
    assert reader.list()['total'] == 1
    assert reader.delete(original['id'])
    with reader.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM assets').fetchone()[0] == 0
    assert reader.load(original['id']) is None


def test_history_overwrite_is_atomic_and_does_not_duplicate_assets(tmp_path):
    history = History(tmp_path/'history.sqlite3')
    history.save(record())
    updated = record(score=.7)
    updated['frame_images'] = {}
    history.save(updated)
    assert history.list()['total'] == 1
    assert history.load('saved-test')['result']['score'] == .7
    with history.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM assets').fetchone()[0] == 3


def test_archived_api_exports_and_delete(monkeypatch):
    job = record()
    main.store.save(job)
    client = TestClient(main.app)
    response = client.get('/api/analyses/saved-test')
    assert response.json()['saved'] is True
    for key in ['preview','frame_images','evidence_images','created_monotonic']:
        assert key not in response.json()
    assert client.get('/api/analyses/saved-test/preview').content == job['preview']
    assert client.get('/api/analyses/saved-test/evidence/0/overlay').content == job['preview']
    assert client.get('/api/history?limit=1').json()['total'] == 1
    assert client.get('/api/history?limit=0').status_code == 422
    report = client.get('/api/analyses/saved-test/report.pdf')
    assert report.headers['content-type'] == 'application/pdf'
    assert report.content.startswith(b'%PDF-')
    exported = client.get('/api/analyses/saved-test/report.json').json()
    assert exported['input_sha256'] == 'a'*64 and 'preview' not in exported
    assert client.delete('/api/analyses/saved-test').status_code == 204
    assert client.get('/api/analyses/saved-test/report.pdf').status_code == 404
    assert client.get('/api/history').json()['items'] == []


def test_export_and_delete_block_running_jobs():
    main.jobs['running-export-test'] = {'id':'running-export-test','status':'processing','created_monotonic':time.monotonic()}
    client = TestClient(main.app)
    try:
        assert client.get('/api/analyses/running-export-test/report.pdf').status_code == 409
        assert client.get('/api/analyses/running-export-test/report.json').status_code == 409
        assert client.delete('/api/analyses/running-export-test').status_code == 409
    finally:
        main.jobs.pop('running-export-test')


def test_flat_maps_have_no_similarity_and_constant_model_is_not_confidence():
    flat = {'signed_score_drops':np.zeros((4,4)).tolist()}
    assert positive_cosine(flat,flat) is None
    crop = Image.new('RGB',(100,100),'gray')
    result = check_stability(crop,.4,flat,lambda images:[.4]*len(images))
    assert result['score_range'] == 0
    assert all(c['positive_map_cosine'] is None for c in result['checks'])
    assert 'Stable predictions can be wrong' in result['note']


def test_map_similarity_responds_to_alignment():
    a = np.zeros((4,4)); a[0,0] = .5
    b = np.zeros((4,4)); b[3,3] = .5
    assert positive_cosine({'signed_score_drops':a},{'signed_score_drops':a}) == 1
    assert positive_cosine({'signed_score_drops':a},{'signed_score_drops':b}) == 0


def test_stability_form_and_completed_persistence(monkeypatch):
    # This persistence test must not depend on a cold real-model Grad-CAM load.
    monkeypatch.setattr(main,'gradcam_evidence',lambda *args,**kwargs: ({},b'fixture'))
    monkeypatch.setattr(main,'health',lambda:{'model_ready':True})
    monkeypatch.setattr(main,'find_faces',lambda image:[{'crop':image,'box':[0,0,128,128]}])
    monkeypatch.setattr(main.detector,'predict',lambda image:.4)
    monkeypatch.setattr(main.detector,'predict_many',lambda images:[.4]*len(images))
    client = TestClient(main.app)
    response = client.post('/api/analyses',files={'file':('test.png',image_bytes())},data={'stability_check':'true'})
    job_id = response.json()['id']
    for _ in range(200):
        job = client.get(f'/api/analyses/{job_id}').json()
        if job['status'] == 'completed': break
        time.sleep(.01)
    assert job['saved'] is True
    assert len(job['result']['stability']['checks']) == 4
    assert job['result']['stability']['face_index'] == 0
    main.jobs.pop(job_id)
    reopened = client.get(f'/api/analyses/{job_id}').json()
    assert reopened['result']['stability'] == job['result']['stability']
    client.delete(f'/api/analyses/{job_id}')


def test_history_save_failure_keeps_live_result(monkeypatch):
    def fail(job): raise OSError('Disk full')
    monkeypatch.setattr(main.store,'save',fail)
    main.jobs['disk-failure-test'] = {'status':'processing'}
    try:
        main.update('disk-failure-test',status='completed',result={'score':.6})
        job = main.jobs['disk-failure-test']
        assert job['status'] == 'completed' and job['result']['score'] == .6
        assert job['saved'] is False and 'history_error' in job
    finally:
        main.jobs.pop('disk-failure-test')


def test_failed_report_is_valid_pdf():
    report = build_report({'id':'failed-test','status':'failed','filename':'bad <tag>.mp4','error':'Could not decode'})
    assert report.startswith(b'%PDF-')
