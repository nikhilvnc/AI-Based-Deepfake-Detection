"""Real local HTTP smoke on the public NASA fixture; not an accuracy benchmark."""
import json
import time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / 'output/research/v06-smoke'
    output.mkdir(parents=True,exist_ok=True)
    summary = []
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=30) as client:
        assert client.get('/api/health').json()['general_model_ready']
        for mode, audit in [('general',True),('facial',False)]:
            response = client.post('/api/analyses',data={'analysis_mode':mode,'stability_check':str(audit).lower()},
                                   files={'file':('public-nasa-smoke.png',(ROOT/'data/samples/astronaut.png').read_bytes(),'image/png')})
            response.raise_for_status()
            job_id=response.json()['id']
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                response=client.get(f'/api/analyses/{job_id}');response.raise_for_status();job=response.json()
                if job['status'] in {'completed','failed'}: break
                time.sleep(.5)
            assert job['status']=='completed', job.get('error',job['status'])
            result=job['result']
            assert 0 <= result['score'] <= 1
            assert len(result['robustness']['checks'])==4
            if mode=='general':
                assert result['robustness']['additional_attribution_views']==17
            assert client.get(f'/api/analyses/{job_id}/evidence/0/overlay').status_code==200
            pdf=client.get(f'/api/analyses/{job_id}/report.pdf');pdf.raise_for_status()
            assert pdf.content.startswith(b'%PDF')
            (output/f'{mode}-audit.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
            summary.append({'mode':mode,'targeted_audit':audit,'job_id':job_id,'score':result['score'],
                            'elapsed_seconds':result['elapsed_seconds'],'pdf_bytes':len(pdf.content),
                            'saved':job.get('saved'),'scope':'Public integration fixture, not labeled detection evaluation'})
            print(json.dumps(summary[-1]),flush=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
