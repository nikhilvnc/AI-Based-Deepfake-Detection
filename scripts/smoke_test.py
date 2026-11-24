"""Live CPU integration checks using public/local demo fixtures, not accuracy metrics.

Default cleanup deletes ONLY jobs created by this run. --keep retains demo jobs.
"""
import argparse
import hashlib
import io
import json
import math
import time
import sys
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.version import APP_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url',default='http://127.0.0.1:8000')
    parser.add_argument('--output',type=Path,default=ROOT/'data/release-smoke.json')
    parser.add_argument('--keep',action='store_true')
    args = parser.parse_args()
    parsed = urlparse(args.base_url)
    if parsed.hostname not in {'127.0.0.1','localhost'} or parsed.scheme != 'http':
        raise SystemExit('Smoke tests are restricted to this device (HTTP loopback).')
    created, results = [], []
    blank = io.BytesIO(); Image.new('RGB',(128,128),'black').save(blank,'PNG')
    with httpx.Client(base_url=args.base_url,timeout=30) as client:
        health = client.get('/api/health'); health.raise_for_status()
        assert health.json().get('version') == APP_VERSION, 'Restart the server with this release before testing'
        assert health.json()['model_ready'], 'Checkpoint files missing'
        try:
            cases = [('image', 'astronaut.png', (ROOT/'data/samples/astronaut.png').read_bytes(),True),
                     ('unsupported','blank.png',blank.getvalue(),False),
                     ('video','video-demo.mp4',(ROOT/'data/samples/video-demo.mp4').read_bytes(),False)]
            for kind,name,payload,stability in cases:
                response = client.post('/api/videos' if kind == 'video' else '/api/analyses',
                                       files={'file':(name,payload)},data={'stability_check':str(stability).lower()})
                response.raise_for_status()
                job_id = response.json()['id']; created.append(job_id)
                deadline = time.monotonic()+240
                while True:
                    job_response = client.get(f'/api/analyses/{job_id}'); job_response.raise_for_status()
                    job = job_response.json()
                    if job['status'] in {'completed','failed'}: break
                    if time.monotonic() > deadline: raise TimeoutError('Analysis did not finish within four minutes')
                    time.sleep(.5)
                assert job['status'] == 'completed',job.get('error')
                assert job['saved'] is True
                assert job['input_sha256'] == hashlib.sha256(payload).hexdigest()
                result = job['result']
                assert 'preview' not in job and 'evidence_images' not in job
                if kind == 'unsupported':
                    assert result['score'] is None and result['verdict'] == 'Unsupported input'
                else:
                    assert math.isfinite(result['score']) and 0 <= result['score'] <= 1
                    assert result['verdict'] == 'Inconclusive' and result['calibrated'] is False
                    assert result['faces']
                    asset = client.get(f'/api/analyses/{job_id}/evidence/0/overlay'); asset.raise_for_status()
                    Image.open(io.BytesIO(asset.content)).verify()
                if stability:
                    assert len(result['stability']['checks']) == 2 and 'error' not in result['stability']
                if kind == 'video':
                    frames = result['frames']
                    assert len(frames) == 16
                    assert any(f['score'] is None for f in frames)
                    assert [f['timestamp'] for f in frames] == sorted(f['timestamp'] for f in frames)
                    values = [f['score'] for f in frames if f['score'] is not None]
                    assert abs(result['score']-sum(values)/len(values)) < 1e-6
                    assert result['peak_score'] == max(values)
                    assert not list((ROOT/'data/uploads').glob(f'veritrace-{job_id}.mp4'))
                    client.get(f'/api/analyses/{job_id}/frames/{frames[0]["index"]}').raise_for_status()
                pdf = client.get(f'/api/analyses/{job_id}/report.pdf'); pdf.raise_for_status()
                assert pdf.content.startswith(b'%PDF-')
                exported = client.get(f'/api/analyses/{job_id}/report.json'); exported.raise_for_status()
                assert exported.json()['result'] == result
                results.append({'case':kind,'filename':name,'passed':True,'score':result['score'],
                                'elapsed_seconds':result['elapsed_seconds'],'verdict':result['verdict']})
                print(f'PASS: {kind}, {result["elapsed_seconds"]} seconds',flush=True)
        finally:
            if not args.keep:
                for job_id in created:
                    response = client.delete(f'/api/analyses/{job_id}')
                    if response.status_code == 204:
                        assert client.get(f'/api/analyses/{job_id}').status_code == 404
                    elif response.status_code == 409:
                        print(f'Job {job_id} is still running; retained for review.',flush=True)
                    else: response.raise_for_status()
    report = {'checked_at':datetime.now(timezone.utc).isoformat(),'version':health.json().get('version'),
              'scope':'Live integration only; no accuracy, calibration or generalization claims.', 'cases':results,
              'test_records_retained':args.keep}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'PASS: reports, history and cleanup. Summary: {args.output}')


if __name__ == '__main__':
    main()
