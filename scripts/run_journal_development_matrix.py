"""Bounded 12-condition development check; never a fresh-holdout evaluator."""
import argparse
import gc
import hashlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.journal_evaluation import CONDITIONS,apply_condition,baseline_canvas,logit_metrics,select_source_threshold,processing_environment
from research.journal_training import WIDTHS,atomic_json,digest_json,load_encoder,normalized_pixels
from research.journal_multiseed import paired_multiseed
from research.protocol import fingerprint,load_manifest


def verify_training(source_run):
    source_run=Path(source_run)
    status=json.loads((source_run/'status.json').read_text())
    if status['stage']!='source_fitting_completed' or not status['complete']:
        raise ValueError('Source-fitting stage must be completed first')
    freeze=json.loads((source_run/'development-freeze.json').read_text())
    registry=json.loads((source_run/'selected-models.json').read_text())
    if registry['development_freeze_sha256']!=digest_json(freeze): raise ValueError('Development freeze hash mismatch')
    for file,digest in freeze['code_sha256'].items():
        if fingerprint(ROOT/file)!=digest: raise ValueError(f'Source implementation changed: {file}')
    for model,items in registry['models'].items():
        selection=json.loads((source_run/model/'heads/selection.json').read_text())
        if items!=selection['selected']: raise ValueError('Selected registry differs from saved selection')
        expected_seeds=freeze['protocol']['training']['seeds']
        if sorted(r['seed'] for r in items)!=sorted(expected_seeds): raise ValueError('Selected seeds differ')
        predictions=json.loads((source_run/model/'heads/source-predictions.json').read_text())
        for item in items:
            path=source_run/model/'heads'/item['checkpoint']
            if fingerprint(path)!=item['checkpoint_sha256']: raise ValueError('Selected head checksum mismatch')
            calibration=[r for r in predictions if r['seed']==item['seed'] and r['split']=='calibration']
            threshold=select_source_threshold([r['label']=='fake' for r in calibration],[r['logit'] for r in calibration])
            if threshold!=item['threshold_logit']: raise ValueError('Frozen threshold does not match source calibration')
    return freeze,registry


def select_development_groups(rows,count):
    if count<2: raise ValueError('At least two development groups required')
    dev=[r for r in rows if r['split']=='dev']
    groups=sorted({r['group_id'] for r in dev},key=lambda g: hashlib.sha256(('journal-dev-pilot-v1:'+g).encode()).hexdigest())
    if count>len(groups): raise ValueError('Not enough development groups')
    selected=[r for r in dev if r['group_id'] in set(groups[:count])]
    if {r['label'] for r in selected}!={'real','fake'}: raise ValueError('Predeclared pilot selection lacks a class')
    return sorted(selected,key=lambda r:r['sha256'])


def evaluate(run,source_run,groups=32):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    lock=run/'run.lock'
    with lock.open('x') as handle: handle.write(str(__import__('os').getpid()))
    started=time.perf_counter()
    def status(stage,**fields):
        record={'stage':stage,'complete':stage=='completed','role':'development plumbing and feasibility only',
                'elapsed_seconds':time.perf_counter()-started,**fields}
        atomic_json(run/'status.json',record); print(json.dumps(record),flush=True)
    try:
        torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        freeze,registry=verify_training(source_run)
        manifest=Path(freeze['manifest'])
        if fingerprint(manifest)!=freeze['manifest_sha256']: raise ValueError('Source manifest changed')
        rows=select_development_groups(load_manifest(manifest),groups)
        plan={'stage':'development_matrix_pilot','source_freeze_sha256':digest_json(freeze),
              'selected_registry_sha256':fingerprint(Path(source_run)/'selected-models.json'),
              'samples':[{k:r[k] for k in ('sha256','label','group_id','split','crop_box')} for r in rows],
              'conditions':list(CONDITIONS),'groups':groups,'batch_size':12,'budget_seconds_per_invocation':1800,
              'environment':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),'processing':processing_environment()},
              'code':{p:fingerprint(ROOT/p) for p in ('scripts/run_journal_development_matrix.py','research/journal_multiseed.py')},
              'final_holdout_execution_enabled':False}
        path=run/'pilot-freeze.json'
        if path.exists():
            if json.loads(path.read_text())!=plan: raise ValueError('Pilot inputs/settings changed')
        else: atomic_json(path,plan)
        results={};total_processed_seconds=0.
        for model,items in registry['models'].items():
            status('loading',model=model,samples=len(rows),groups=groups)
            record_path=run/f'{model}-predictions.json'
            records=json.loads(record_path.read_text()) if record_path.exists() else []
            row_by_id={r['sha256']:r for r in rows}
            expected_seeds={i['seed'] for i in items};seen=set()
            for r in records:
                key=(r['sample_id'],r['condition'],r['seed'])
                if key in seen or r['sample_id'] not in row_by_id or r['condition'] not in CONDITIONS or r['seed'] not in expected_seeds:
                    raise ValueError('Invalid duplicate/unexpected pilot prediction')
                source=row_by_id[r['sample_id']]
                if r['pilot_sha256']!=digest_json(plan) or r['model_id']!=model or any(r[k]!=source[k] for k in ('label','group_id')):
                    raise ValueError('Prediction metadata differs from pilot')
                seen.add(key)
            completed={r['sha256'] for r in rows if all((r['sha256'],c,s) in seen for c in CONDITIONS for s in expected_seeds)}
            if len(records)!=len(completed)*len(CONDITIONS)*len(items): raise ValueError('Partial sample record is invalid')
            encoder=load_encoder(model,freeze['weights'][model]['sha256'])
            heads={}
            for item in items:
                head=nn.Linear(WIDTHS[model],1)
                saved=torch.load(Path(source_run)/model/'heads'/item['checkpoint'],map_location='cpu',weights_only=True)
                head.load_state_dict(saved['state_dict']);heads[item['seed']]=head.eval()
            for row in rows:
                if row['sha256'] in completed: continue
                if time.perf_counter()-started>plan['budget_seconds_per_invocation']: raise TimeoutError('Development matrix time budget exceeded; saved rows retained')
                content=row['resolved_path'].read_bytes()
                if hashlib.sha256(content).hexdigest()!=row['sha256']: raise ValueError('Pilot image changed')
                with Image.open(io.BytesIO(content)) as image: canvas=baseline_canvas(image)
                tick=time.perf_counter()
                inputs=torch.stack([normalized_pixels(apply_condition(canvas,c)) for c in CONDITIONS])
                with torch.inference_mode():
                    features=encoder(inputs)
                    outputs={seed:head(features).squeeze(1).tolist() for seed,head in heads.items()}
                total_processed_seconds+=time.perf_counter()-tick
                if not all(np.isfinite(v).all() for v in outputs.values()): raise ValueError('Nonfinite pilot logits')
                for seed,values in outputs.items():
                    for condition,value in zip(CONDITIONS,values):
                        records.append({'sample_id':row['sha256'],'asset_sha256':row['sha256'],'group_id':row['group_id'],
                            'label':row['label'],'model_id':model,'seed':seed,'domain':'OpenForensics-development',
                            'condition':condition,'logit':value,'crop_box':row['crop_box'],'pilot_sha256':digest_json(plan)})
                atomic_json(record_path,records);completed.add(row['sha256'])
                if len(completed)%8==0 or len(completed)==len(rows): status('scoring',model=model,processed=len(completed),total=len(rows))
            del encoder;gc.collect()
            thresholds={item['seed']:item['threshold_logit'] for item in items}
            absolute={}
            for condition in CONDITIONS:
                absolute[condition]={}
                for seed,threshold in thresholds.items():
                    subset=[r for r in records if r['condition']==condition and r['seed']==seed]
                    absolute[condition][seed]=logit_metrics([r['label']=='fake' for r in subset],[r['logit'] for r in subset],threshold)
            paired={c:paired_multiseed(records,c,thresholds,family_size=6) for c in freeze['protocol']['primary_conditions']}
            results[model]={'absolute':absolute,'primary_paired':paired}
            atomic_json(run/'metrics.json',{'role':'development pilot; not final study evidence','models':results})
        lines=['# Development degradation pipeline check','','This small source-development subset is for plumbing/feasibility, not final accuracy or generalization.','',
               f'{len(rows)} images from {groups} connected source groups; 12 conditions; both models and all selected seeds.','',
               '| Configuration | Condition | Mean AUROC | Mean fake recall | Mean FPR |','| --- | --- | ---: | ---: | ---: |']
        for model,result in results.items():
            for c,seed_metrics in result['absolute'].items():
                means=[np.mean([r[k] for r in seed_metrics.values()]) for k in ('auroc','fake_recall','fpr')]
                lines.append(f'| {model} | {c} | {means[0]:.4f} | {means[1]:.4f} | {means[2]:.4f} |')
        lines+=['','Primary paired group intervals and separate seed variability are in metrics.json. No input or condition was selected by its prediction.',
                'Warm-up-controlled publication latency and an independently sourced final holdout remain separate work.','']
        (run/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        status('completed',samples=len(rows),groups=groups,conditions=len(CONDITIONS),models=len(results),
               current_invocation_processing_seconds=total_processed_seconds,final_holdout_execution_enabled=False)
    except Exception as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}');raise
    finally: lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,default=ROOT/'output/research/journal-source-v1-20261103')
    parser.add_argument('--run',type=Path,default=ROOT/'output/research/journal-development-matrix-20261103')
    parser.add_argument('--groups',type=int,default=32)
    args=parser.parse_args();evaluate(args.run,args.source_run,args.groups)
