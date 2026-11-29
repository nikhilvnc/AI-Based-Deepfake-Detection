"""Exercise protected production mode with real models and isolated test history."""
import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='output/production-review')
    args=parser.parse_args(); out=(ROOT/args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    password=secrets.token_urlsafe(36)
    env=os.environ|{'VERITRACE_ENV':'production','VERITRACE_USERNAME':'smoke-operator','VERITRACE_PASSWORD':password,
                    'VERITRACE_PUBLIC_ORIGIN':'https://example.test','VERITRACE_DATA_DIR':str(out/('smoke-data-'+secrets.token_hex(4))),
                    'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1'}
    log=(out/'smoke-server.log').open('w',encoding='utf-8')
    child=subprocess.Popen([sys.executable,'-m','uvicorn','backend.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    summary={'mode':'Protected production mode, real checkpoints, isolated test data','checks':[],'analyses':[]}
    def checked(name,condition):
        if not condition: raise AssertionError(name)
        summary['checks'].append(name);print(name,flush=True)
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',headers={'Host':'example.test'},timeout=60) as client:
            for _ in range(60):
                if child.poll() is not None: raise RuntimeError('Server exited; see smoke-server.log')
                try:
                    if client.get('/livez').status_code==200: break
                except httpx.HTTPError: pass
                time.sleep(1)
            else: raise TimeoutError('Server startup timed out')
            checked('Anonymous application access denied',client.get('/').status_code==401)
            checked('Anonymous history access denied',client.get('/api/history').status_code==401)
            client.auth=('smoke-operator',password)
            checked('Authenticated UI served',client.get('/').status_code==200)
            checked('Production models ready',client.get('/api/health').json()['unified_ready'])
            checked('Cross-site mutation denied',client.post('/api/analyses',headers={'Origin':'https://attacker.test'}).status_code==403)
            checked('Invalid image rejected',client.post('/api/analyses',files={'file':('invalid.png',b'not an image')}).status_code==415)
            for kind,name in [('image','astronaut.png'),('video','video-demo.mp4')]:
                path=ROOT/'data/samples'/name
                if not path.exists(): raise RuntimeError(f'Missing integration fixture: {path}')
                start=time.perf_counter()
                response=client.post('/api/videos' if kind=='video' else '/api/analyses',data={'analysis_mode':'auto'},files={'file':(name,path.read_bytes())})
                checked(kind+' upload accepted',response.status_code==202)
                job_id=response.json()['id']
                for _ in range(300):
                    job=client.get('/api/analyses/'+job_id).json()
                    if job['status'] in ('completed','failed'): break
                    time.sleep(1)
                checked(kind+' real inference completed',job['status']=='completed')
                result=job['result']
                checked(kind+' verdict and confidence valid',result['verdict'] in ('REAL','FAKE','INCONCLUSIVE') and 0<=result['confidence']<=1)
                subjects=result['subjects'] if kind=='image' else [s for f in result['frames'] for s in f.get('subjects',[])]
                checked(kind+' measured human landmarks available',any(s['kind']=='human' and len(s.get('landmarks',{}))==5 for s in subjects))
                checked(kind+' Grad-CAM available','error' not in result['image_gradcam'])
                checked(kind+' consistency probes available',len(result['robustness']['checks'])==4)
                checked(kind+' preview available',client.get(f'/api/analyses/{job_id}/preview').headers.get('content-type')=='image/jpeg')
                checked(kind+' heatmap asset available',client.get(f'/api/analyses/{job_id}/evidence/99/gradcam').status_code==200)
                pdf=client.get(f'/api/analyses/{job_id}/report.pdf')
                checked(kind+' PDF report generated',pdf.status_code==200 and pdf.content.startswith(b'%PDF-'))
                (out/f'smoke-{kind}.pdf').write_bytes(pdf.content)
                exported=client.get(f'/api/analyses/{job_id}/report.json').json()
                checked(kind+' JSON report consistent',exported['result']['verdict']==result['verdict'])
                if kind=='video':
                    checked('Video samples and frame assets available',len(result['frames'])>1 and client.get(f'/api/analyses/{job_id}/frames/{result["frames"][0]["index"]}').status_code==200)
                checked(kind+' history persisted',job['saved'] and any(x['id']==job_id for x in client.get('/api/history').json()['items']))
                summary['analyses'].append({'kind':kind,'seconds':round(time.perf_counter()-start,2),'verdict':result['verdict'],'models':result['models']})
                checked(kind+' deletion complete',client.delete('/api/analyses/'+job_id).status_code==204 and client.get('/api/analyses/'+job_id).status_code==404)
            checked('Temporary videos removed',not list((Path(env['VERITRACE_DATA_DIR'])/'uploads').glob('*.mp4')))
        summary['status']='passed'
    except Exception as exc:
        summary['status']='failed';summary['error']=str(exc);raise
    finally:
        child.terminate()
        try: child.wait(timeout=20)
        except subprocess.TimeoutExpired: child.kill();child.wait()
        log.close()
        (out/'e2e-results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':main()
