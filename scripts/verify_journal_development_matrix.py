"""Verify a completed development pilot and baseline agreement with source fitting."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.journal_evaluation import logit_metrics
from research.journal_training import atomic_json,digest_json
from research.protocol import fingerprint
from scripts.run_journal_development_matrix import verify_training


def verify(run,source_run):
    run,source_run=Path(run),Path(source_run)
    status=json.loads((run/'status.json').read_text())
    if status['stage']!='completed' or not status['complete']: raise ValueError('Pilot is not complete')
    plan=json.loads((run/'pilot-freeze.json').read_text())
    freeze,registry=verify_training(source_run)
    if plan['source_freeze_sha256']!=digest_json(freeze): raise ValueError('Source binding differs')
    if plan['selected_registry_sha256']!=fingerprint(source_run/'selected-models.json'): raise ValueError('Selected registry changed')
    for file,digest in plan['code'].items():
        if fingerprint(ROOT/file)!=digest: raise ValueError('Pilot code changed')
    samples={r['sha256']:r for r in plan['samples']}
    if any(r['split']!='dev' for r in samples.values()): raise ValueError('Pilot contains nondevelopment samples')
    metrics=json.loads((run/'metrics.json').read_text())['models']
    summary={}
    for model,items in registry['models'].items():
        predictions=json.loads((run/f'{model}-predictions.json').read_text())
        source=json.loads((source_run/model/'heads/source-predictions.json').read_text())
        source={(r['sha256'],r['seed']):r for r in source if r['split']=='dev'}
        expected={(key,c,item['seed']) for key in samples for c in plan['conditions'] for item in items}
        seen=set();differences=[]
        for row in predictions:
            key=(row['sample_id'],row['condition'],row['seed'])
            if key not in expected or key in seen: raise ValueError('Duplicate/unexpected prediction')
            seen.add(key); sample=samples[row['sample_id']]
            if row['pilot_sha256']!=digest_json(plan) or row['model_id']!=model or row['asset_sha256']!=row['sample_id']:
                raise ValueError('Prediction provenance differs')
            if any(row[k]!=sample[k] for k in ('label','group_id','crop_box')): raise ValueError('Sample metadata differs')
            if not np.isfinite(row['logit']): raise ValueError('Nonfinite logit')
            if row['condition']=='baseline':
                old=source[(row['sample_id'],row['seed'])]
                if old['label']!=row['label'] or old['group_id']!=row['group_id']: raise ValueError('Source prediction lineage differs')
                differences.append(abs(row['logit']-old['logit']))
        if seen!=expected: raise ValueError('Incomplete prediction grid')
        maximum=max(differences)
        if maximum>1e-3: raise ValueError(f'Baseline logits differ materially from source cache: {maximum}')
        for condition in plan['conditions']:
            for item in items:
                rows=[r for r in predictions if r['condition']==condition and r['seed']==item['seed']]
                recomputed=logit_metrics([r['label']=='fake' for r in rows],[r['logit'] for r in rows],item['threshold_logit'])
                if recomputed!=metrics[model]['absolute'][condition][str(item['seed'])]: raise ValueError('Saved metrics do not reproduce')
        summary[model]={'records':len(predictions),'baseline_max_absolute_logit_difference':maximum,
                        'prediction_sha256':fingerprint(run/f'{model}-predictions.json'),'absolute_metrics_reproduced':True}
    result={'verified':True,'role':'development-only pilot verification; no accuracy certification',
            'samples':len(samples),'groups':len({r['group_id'] for r in samples.values()}),
            'class_counts':{label:sum(r['label']==label for r in samples.values()) for label in ('real','fake')},
            'conditions':len(plan['conditions']),'models':summary,'pilot_sha256':digest_json(plan),
            'metrics_sha256':fingerprint(run/'metrics.json'),'final_holdout_execution_enabled':False}
    atomic_json(run/'verification.json',result); print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'output/research/journal-development-matrix-20261103')
    parser.add_argument('--source-run',type=Path,default=ROOT/'output/research/journal-source-v1-20261103')
    args=parser.parse_args();verify(args.run,args.source_run)
