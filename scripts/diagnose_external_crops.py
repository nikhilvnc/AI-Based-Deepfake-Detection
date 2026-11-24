"""Exploratory framing check on the already-inspected external diagnostic subset."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.media import find_faces
from research.model import load_checkpoint, pixels
from research.protocol import load_manifest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/research/external-diagnostics-20261101'


def run():
    torch.set_num_threads(4)
    diagnostic = json.loads((OUT/'diagnostics.json').read_text())
    selected = [r for r in diagnostic['spot_checks'] if r['domain']=='external']
    rows = {r['sha256']: r for r in load_manifest(ROOT/'data/research/swappir/manifest.csv')}
    model, _ = load_checkpoint(ROOT/'models/research/openforensics-vit-adapter-20261031.pt')
    results = []
    for record in selected:
        with Image.open(rows[record['sha256']]['resolved_path']) as im:
            faces = find_faces(im.convert('RGB'))
        result = dict(sha256=record['sha256'], label=record['label'],
            original_score=record['rerun_score'], detected_faces=len(faces))
        if faces:
            # Largest detected face, fixed app margin, without score-driven selection.
            with torch.inference_mode():
                result['crop_score'] = float(model(pixels(faces[0]['crop'])[None])[0].sigmoid()[0])
            result['box'] = faces[0]['box']
        results.append(result)
    detected = [r for r in results if 'crop_score' in r]
    summary = {'purpose': 'Post-test framing diagnostic; not a replacement external benchmark',
        'selection': 'Same first 16 per class as the diagnostic; largest Haar face with fixed 15% margin',
        'samples': len(results), 'detected': len(detected),
        'original_accuracy_on_detected': float(np.mean([(r['original_score']>=.5)==(r['label']=='fake') for r in detected])) if detected else None,
        'crop_accuracy_on_detected': float(np.mean([(r['crop_score']>=.5)==(r['label']=='fake') for r in detected])) if detected else None,
        'crop_fake_predictions': sum(r['crop_score']>=.5 for r in detected), 'rows': results}
    (OUT/'crop-diagnostics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}, indent=2))


if __name__=='__main__':
    run()
