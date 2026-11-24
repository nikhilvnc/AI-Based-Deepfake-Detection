"""Automatic video integration check using the local montage and no-face title card.

This is a functional fixture, not a labeled detector-accuracy benchmark.
"""
import json
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/'output/research/v07-smoke';output.mkdir(parents=True,exist_ok=True)
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=30) as client:
        response=client.post('/api/videos',data={'analysis_mode':'auto'},files={
            'file':('video-demo.mp4',(ROOT/'data/samples/video-demo.mp4').read_bytes(),'video/mp4')})
        response.raise_for_status();job_id=response.json()['id']
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            response=client.get(f'/api/analyses/{job_id}');response.raise_for_status();job=response.json()
            if job['status'] in {'completed','failed'}:break
            time.sleep(1)
        assert job['status']=='completed',job.get('error',job['status'])
        result=job['result']
        assert result['verdict'] in {'REAL','FAKE','INCONCLUSIVE'}
        assert 0<=result['confidence']<=1 and result['media_assessment'] and result['reason']
        assert result['sampled_frames']==16 and result['scored_frames']==16
        assert client.get(f'/api/analyses/{job_id}/evidence/99/gradcam').status_code==200
        pdf=client.get(f'/api/analyses/{job_id}/report.pdf');pdf.raise_for_status()
        assert pdf.content.startswith(b'%PDF')
        (output/'video.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
        (ROOT/'output/pdf/v07-video-report.pdf').write_bytes(pdf.content)
        print(json.dumps({'job_id':job_id,'verdict':result['verdict'],'confidence':result['confidence'],
                          'samples':result['sampled_frames'],'human_face_samples':result['face_frames'],
                          'seconds':result['elapsed_seconds'],'pdf_bytes':len(pdf.content)}))


if __name__=='__main__':main()
