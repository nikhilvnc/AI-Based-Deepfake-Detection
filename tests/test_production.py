import io
from dataclasses import replace
from types import SimpleNamespace
import pytest
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.config import Settings
from backend.security import SecurityMiddleware
from backend.history import History
from backend import main


def protected(tmp_path):
    s=Settings(True,tmp_path,'operator','a-test-password-at-least-32-characters','https://example.test',('example.test',))
    app=FastAPI()
    @app.api_route('/api/data',methods=['GET','POST','DELETE'])
    def data(): return {'ok':True}
    app.add_middleware(SecurityMiddleware,settings=s)
    return TestClient(app,base_url='https://example.test'),s


def test_authentication_and_browser_boundaries(tmp_path):
    client,s=protected(tmp_path)
    assert client.get('/api/data').status_code==401
    assert client.get('/api/data',auth=('operator','bad')).status_code==401
    auth=(s.username,s.password)
    response=client.get('/api/data',auth=auth)
    assert response.status_code==200
    assert response.headers['cache-control']=='no-store'
    assert response.headers['x-content-type-options']=='nosniff'
    assert response.headers['x-frame-options']=='DENY'
    for origin in ('https://attacker.test','null','https://example.test.evil'):
        assert client.post('/api/data',auth=auth,headers={'Origin':origin}).status_code==403
    assert client.post('/api/data',auth=auth,headers={'Origin':s.origin}).status_code==200
    assert client.delete('/api/data',auth=auth,headers={'Sec-Fetch-Site':'cross-site'}).status_code==403
    for host in ('attacker.test','example.test@attacker.test','example.test/path','example.test:invalid'):
        assert client.get('/api/data',auth=auth,headers={'Host':host}).status_code==400
    assert client.get('/livez').json()=={'status':'ok'}
    assert s.password not in repr(s)


def test_production_fails_closed(monkeypatch):
    monkeypatch.setenv('VERITRACE_ENV','production')
    monkeypatch.delenv('VERITRACE_PASSWORD',raising=False)
    with pytest.raises(ValueError): Settings.from_env()
    monkeypatch.setenv('VERITRACE_USERNAME','operator')
    monkeypatch.setenv('VERITRACE_PASSWORD','x'*32)
    monkeypatch.setenv('VERITRACE_PUBLIC_ORIGIN','http://example.test')
    with pytest.raises(ValueError): Settings.from_env()
    monkeypatch.setenv('VERITRACE_PUBLIC_ORIGIN','https://example.test')
    assert Settings.from_env().production


def test_restart_marks_accepted_jobs_failed_without_losing_preview(tmp_path):
    store=History(tmp_path/'history.sqlite3')
    store.save({'id':'one','status':'queued','preview':b'preview','created_at':'today'})
    store.recover_interrupted()
    metadata=store.load('one',include_assets=False)
    assert metadata['status']=='failed' and 'preview' not in metadata
    assert store.asset('one','preview')==b'preview'
    assert store.delete('one')
    assert store.asset('one','preview') is None


def test_submission_failure_does_not_leave_queued_jobs(monkeypatch):
    job='submission-failure'
    main.jobs[job]={'id':job,'status':'queued'}
    def fail(*args): raise RuntimeError('executor unavailable')
    monkeypatch.setattr(main,'worker',SimpleNamespace(submit=fail))
    with pytest.raises(main.HTTPException) as error: main.submit_job(job,lambda:None)
    assert error.value.status_code==503
    assert job not in main.jobs and main.store.load(job) is None


def test_metadata_poll_does_not_load_blobs(monkeypatch):
    main.store.save({'id':'saved-metadata','status':'completed','created_at':'today','preview':b'x'*1000})
    original=main.store.load
    calls=[]
    def load(job_id,include_assets=True):
        calls.append(include_assets)
        return original(job_id,include_assets=include_assets)
    monkeypatch.setattr(main.store,'load',load)
    client=TestClient(main.app)
    assert client.get('/api/analyses/saved-metadata').status_code==200
    assert calls==[False]
    assert client.get('/api/analyses/saved-metadata/preview').content==b'x'*1000
    assert calls==[False]
