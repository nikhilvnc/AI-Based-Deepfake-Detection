"""Post-test diagnostics only: never fit models or alter evaluation artifacts."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import MODEL_DIR
from research.model import load_checkpoint, pixels
from research.protocol import load_manifest, fingerprint
from research.reliability import predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/research/external-diagnostics-20261101'


def describe(values):
    a = np.asarray(values, float)
    return dict(zip(('min', 'p50', 'p95', 'max'), map(float, np.quantile(a, [0, .5, .95, 1]))))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    source = json.loads((ROOT/'output/research/vit-adapter-20261031/features.json').read_text())
    external = json.loads((ROOT/'output/research/swappir-external-20261101/features.json').read_text())
    fitted = json.loads((ROOT/'output/research/vit-adapter-20261031/results.json').read_text())
    checkpoint = ROOT/'models/research/openforensics-vit-adapter-20261031.pt'
    assert fingerprint(checkpoint) == external['checkpoint_sha256'] == source['checkpoint_sha256']
    manifests = {'source': ROOT/'data/research/openforensics/prepared/manifest.csv',
                 'external': ROOT/'data/research/swappir/manifest.csv'}
    findings = {'source': source['findings'], 'external': external['findings']}
    report = {'purpose': 'Post-test debugging, not new held-out validation or model selection',
              'checkpoint_sha256': fingerprint(checkpoint), 'domains': {}, 'spot_checks': []}
    selected = []
    for domain, manifest in manifests.items():
        rows = load_manifest(manifest)
        by_hash = {r['sha256']: r for r in rows}
        data = findings[domain]
        assert fingerprint(manifest) == (source if domain == 'source' else external)['manifest_sha256']
        for r in data:
            actual = by_hash[r['sha256']]
            assert actual['label'] == r['label'] and actual['path'] == r['path']
        test = [r for r in data if r['split'] == 'test']
        details = {}
        for label in ('real', 'fake'):
            part = [r for r in test if r['label'] == label]
            scores = np.array([r['score'] for r in part])
            details[label] = {'count': len(part), 'scores': describe(scores),
                'scores_below_calibrator_clip': int((scores < 1e-6).sum()),
                'features': {f: describe([r['features'][f] for r in part]) for f in part[0]['features']}}
            # Fixed first 16 per class in existing manifest order, without score selection.
            selected.extend((domain, r, by_hash[r['sha256']]) for r in part[:16])
        report['domains'][domain] = details
    saved = fitted['ablations']['evidence_stability']
    rows = external['findings']
    scores = np.array([r['score'] for r in rows])
    logits = np.log(np.clip(scores, 1e-6, 1-1e-6)/np.clip(1-scores, 1e-6, 1-1e-6))[:, None]
    calibrated = predict(fitted['calibrator'], logits)
    confidence = np.where(calibrated >= fitted['threshold'], calibrated, 1-calibrated)
    x = np.array([[confidence[i] if f == 'confidence' else r['features'][f]
                   for f in saved['features']] for i, r in enumerate(rows)])
    z = (x-np.array(saved['model']['mean']))/np.array(saved['model']['scale'])
    contributions = z*np.array(saved['model']['weights'][1:])
    raw_reliability_logits = contributions.sum(1)+saved['model']['weights'][0]
    report['reliability'] = {'unclipped_logits': describe(raw_reliability_logits),
        'above_30_clip': int((raw_reliability_logits > 30).sum()),
        'probabilities': describe(predict(saved['model'], x)),
        'feature_z_scores': {f: describe(z[:, i]) for i, f in enumerate(saved['features'])},
        'feature_logit_contributions': {f: describe(contributions[:, i]) for i, f in enumerate(saved['features'])}}
    from transformers import ViTImageProcessor, ViTForImageClassification
    processor = ViTImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model, _ = load_checkpoint(checkpoint)
    base = ViTForImageClassification.from_pretrained(MODEL_DIR, local_files_only=True).eval()
    assert {int(k): v.lower() for k, v in base.config.id2label.items()} == {0: 'real', 1: 'fake'}
    sheet = Image.new('RGB', (8*160, 4*180), 'white')
    draw = ImageDraw.Draw(sheet)
    tile = 0
    for index, (domain, saved_row, row) in enumerate(selected):
        with Image.open(row['resolved_path']) as im:
            im = im.convert('RGB')
        ours = pixels(im)[None]
        official = processor(images=im, return_tensors='pt')['pixel_values']
        with torch.inference_mode():
            score = float(model(ours)[0].sigmoid()[0])
            base_score = float(base(pixel_values=official).logits.softmax(-1)[0, 1])
        report['spot_checks'].append(dict(domain=domain, label=row['label'], sha256=row['sha256'],
            saved_score=saved_row['score'], rerun_score=score, original_classifier_score=base_score,
            preprocessing_max_abs_difference=float((ours-official).abs().max())))
        if index % 16 < 8:
            xx, yy = (tile % 8)*160, (tile//8)*180
            thumb = im.copy(); thumb.thumbnail((160, 150))
            sheet.paste(thumb, (xx, yy))
            draw.text((xx+2, yy+152), f'{domain} {row["label"]}', fill='black')
            tile += 1
        if (index+1) % 8 == 0:
            print(f'Diagnostic inference {index+1}/{len(selected)}', flush=True)
    sheet.save(OUT/'input-contact-sheet.jpg')
    report['max_saved_score_difference'] = max(abs(r['rerun_score']-r['saved_score']) for r in report['spot_checks'])
    report['max_preprocessing_difference'] = max(r['preprocessing_max_abs_difference'] for r in report['spot_checks'])
    report['spot_check_accuracy'] = {domain: {model_name: float(np.mean([
        (r[key] >= .5) == (r['label']=='fake') for r in report['spot_checks'] if r['domain']==domain]))
        for model_name, key in [('adapter', 'rerun_score'), ('original_classifier', 'original_classifier_score')]}
        for domain in findings}
    (OUT/'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: report[k] for k in ('max_saved_score_difference', 'max_preprocessing_difference', 'spot_check_accuracy')}, indent=2))


if __name__ == '__main__':
    run()
