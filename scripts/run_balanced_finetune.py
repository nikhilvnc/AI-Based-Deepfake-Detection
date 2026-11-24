"""Bounded end-to-end domain-balanced adaptation, fixed configuration."""
import sys,json,csv,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from research.protocol import load_manifest,fingerprint,independent_groups
from research.model import load_checkpoint,pixels
from scripts.prepare_augmentation_pilot import select_groups
from scripts.run_multidomain_transfer import partition,metrics
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/research/balanced-finetune-20261102'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise ValueError('Preserve existing run')
    start=time.monotonic()
    def status(stage,**kw):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,elapsed_seconds=time.monotonic()-start,**kw),indent=2))
    try:
        source=load_manifest(ROOT/'output/research/augmentation-pilot-v2-20261102/manifest.csv')
        rows=select_groups([r for r in source if r['split']=='train'],600,300)+[r for r in source if r['split']=='dev']
        rows+=partition(load_manifest(ROOT/'data/research/swappir/manifest.csv'))
        keys=['path','label','split','source_id','identity_id','dataset','method','mask_path']
        with (OUT/'manifest.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            for r in rows:w.writerow({k:r[k] for k in keys}|{'path':str(r['resolved_path']),'mask_path':str(r['resolved_mask']) if r['resolved_mask'] else ''})
        rows=load_manifest(OUT/'manifest.csv')
        counts=Counter(r['dataset']+'/'+r['split']+'/'+r['label'] for r in rows)
        traincounts=[v for k,v in counts.items() if '/train/' in k]
        if len(traincounts)!=4 or max(traincounts)-min(traincounts)>10:raise ValueError('Domain/class imbalance')
        p=dict(manifest=str((OUT/'manifest.csv').relative_to(ROOT)),manifest_sha256=fingerprint(OUT/'manifest.csv'),
            recipes={'A':'fixed'},epochs=3,batch_size=16,backbone='resnet18',seed=42,lr=.0001,threads=4,
            initialization='Existing ImageNet ResNet18; fresh training, no test selection',counts=dict(counts),
            budget_seconds=2700,budget_bytes=500000000,code_sha256=fingerprint(__file__),
            criteria='Swappir test AUROC >= .75; balanced accuracy >= .70; fake recall >= .60; source dev balanced accuracy >= .90',
            limitation='Previously inspected Swappir repartitioned; exploratory only. Three epochs fixed; no external threshold tuning')
        (OUT/'protocol.json').write_text(json.dumps(p,indent=2));status('training')
        with (OUT/'execution.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'-u','scripts/train_augmentation_pilot.py',str(OUT),'A'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    if time.monotonic()-start>2700:raise TimeoutError('45-minute cap')
                    if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())>350000000:raise RuntimeError('Storage reserve cap')
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                if child.returncode:raise RuntimeError('Trainer failed; see execution.log')
            finally:
                if child.poll() is None:child.terminate();child.wait()
        status('evaluating');torch.set_num_threads(4)
        model,checkpoint=load_checkpoint(OUT/'A/checkpoint.pt');results={};predictions=[]
        for domain,split in [('OpenForensics','dev'),('swappir_gpen_lfw','dev'),('swappir_gpen_lfw','test')]:
            part=[r for r in rows if r['dataset']==domain and r['split']==split];scores=[]
            with torch.inference_mode():
                for i in range(0,len(part),16):
                    if time.monotonic()-start>2700:raise TimeoutError('45-minute cap')
                    batch=[]
                    for r in part[i:i+16]:
                        with Image.open(r['resolved_path']) as im:batch.append(pixels(im))
                    logits,_=model(torch.stack(batch));scores.extend(torch.sigmoid(logits).tolist())
            y=np.array([r['label']=='fake' for r in part]);results[domain+'/'+split]=metrics(y,np.array(scores),independent_groups(part))
            predictions.extend(dict(sha256=r['sha256'],source_id=r['source_id'],identity_id=r['identity_id'],label=r['label'],split=split,score=s) for r,s in zip(part,scores))
        t=results['swappir_gpen_lfw/test'];s=results['OpenForensics/dev']
        supported=t['auroc']>=.75 and t['balanced_accuracy']>=.70 and 1-t['fnr']>=.60 and s['balanced_accuracy']>=.90
        (OUT/'results.json').write_text(json.dumps(dict(results=results,criteria_met=bool(supported),predictions=predictions,validated=False),indent=2,default=float,allow_nan=False))
        lines=['# Balanced end-to-end training results','','Previously inspected domains: exploratory evaluation only.','', '| Evaluation | Accuracy | AUROC | Fake recall |','| --- | ---: | ---: | ---: |']
        for k,m in results.items():lines.append(f'| {k} | {m["accuracy"]:.2%} | {m["auroc"]:.4f} | {1-m["fnr"]:.2%} |')
        lines+=['',f'Predeclared criteria met: {supported}.','Fixed threshold 0.5. No independent-validation or unknown-generator claim.']
        (OUT/'report.md').write_text('\n'.join(lines));status('complete',criteria_met=bool(supported))
    except BaseException as e:status('failed',error=str(e));raise

if __name__=='__main__':main()
