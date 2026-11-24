"""Whole-image detector audit with fixed input probes; no calibration or tuning."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.general_detector import general_detector, MODEL_ID, REVISION
from backend.media import decode_image
from backend.probe_review import probe_review
from scripts.evaluate import load_manifest, metrics
from research.statistics import detection_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    if not general_detector.ready():
        raise SystemExit('Run scripts/download_general_model.py first.')
    findings = []
    for index, row in enumerate(rows):
        item = {k:v for k,v in row.items() if k != 'resolved_path'}
        item['score'] = None
        started = time.perf_counter()
        try:
            image = decode_image(row['resolved_path'].read_bytes()).resize((224,224),Image.Resampling.BILINEAR)
            item['score'] = general_detector.predict_many([image])[0]
            item['robustness'] = probe_review(image,item['score'],general_detector.predict_many)
        except Exception as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
        item['elapsed_seconds'] = time.perf_counter()-started
        findings.append(item)
        print(f'{index+1}/{len(rows)}',flush=True)
    splits = {}
    for split in ('dev','test'):
        selected = [r for r in findings if r['split'] == split]
        conditions = {}
        for condition in range(5):
            values = []
            for row in selected:
                score = row['score'] if condition == 0 else row.get('robustness',{}).get('checks',[{}]*4)[condition-1].get('score')
                values.append({'label':row['label'],'score':score})
            summary = metrics(values)
            scored = [r for r in values if r['score'] is not None]
            if scored:
                detailed = detection_metrics([r['label']=='fake' for r in scored], [r['score'] for r in scored])
                summary.update({k:detailed[k] for k in ('brier','ece','average_precision')})
                summary['accuracy'] = (summary['tp']+summary['tn'])/len(scored)
            conditions[['original','jpeg75','jpeg50','resize50','blur07'][condition]] = summary
        splits[split] = conditions
    times = [r['elapsed_seconds'] for r in findings]
    report = {'model_id':MODEL_ID,'revision':REVISION,'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'thresholds_activated':False, 'calibrated':False,
              'scope':'Probes on 224-square model inputs. Not native-resolution corruption, a calibrated policy or proof of generalization.',
              'latency_seconds': {'p50':float(np.median(times)), 'p95':float(np.quantile(times,.95)),
                                  'note':'Includes first model load; sequential score + probes, no attribution.'},
              'splits':splits, 'findings':findings}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
