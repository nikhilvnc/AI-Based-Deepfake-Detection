"""Fixed-cost domain coverage repair. Existing inspected data: exploratory only."""
import sys,json,time,hashlib
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from research.model import load_checkpoint,pixels
from research.protocol import load_manifest,independent_groups,fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/research/multidomain-transfer-20261102'

def partition(rows):
    groups=defaultdict(list)
    for r,g in zip(rows,independent_groups(rows)):groups[g].append(r)
    groups=sorted(groups.values(),key=lambda rs:(-len(rs),hashlib.sha256(min(r['sha256'] for r in rs).encode()).hexdigest()))
    counts=Counter();targets={'train':.6*len(rows),'dev':.2*len(rows),'test':.2*len(rows)}
    result=[]
    for group in groups:
        split=max(targets,key=lambda k:targets[k]-counts[k])
        counts[split]+=len(group)
        result.extend(dict(r,split=split) for r in group)
    for split in targets:
        if {r['label'] for r in result if r['split']==split}!={'real','fake'}:raise ValueError('Missing class')
    return result

def fit(x,y,domains):
    # Fit normalization and equal domain/class weights on training rows only.
    mean=x.mean(0);scale=x.std(0).clamp_min(.01)
    z=(x-mean)/scale
    counts=Counter(zip(domains,y.tolist()))
    w=torch.tensor([1/counts[(d,t)] for d,t in zip(domains,y.tolist())]);w/=w.mean()
    torch.manual_seed(42);head=torch.nn.Linear(x.shape[1],1)
    opt=torch.optim.Adam(head.parameters(),lr=.02)
    for _ in range(300):
        opt.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(head(z).squeeze(1),y,reduction='none')*w).mean()+.01*head.weight.square().sum()
        loss.backward();opt.step()
    return head,mean,scale

def metrics(y,p,groups):
    from research.statistics import detection_metrics
    m=detection_metrics(y,p)
    m['threshold_status']='Predeclared fixed 0.5; no test tuning'
    m['accuracy']=float(((p>=.5)==y).mean())
    m['balanced_accuracy']=float((((p[y==1]>=.5).mean())+((p[y==0]<.5).mean()))/2)
    m['independent_groups']=len(set(groups));return m

def main():
    torch.set_num_threads(4);torch.manual_seed(42);start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise ValueError('Preserve existing experiment')
    def status(stage,**kw):
        (OUT/'status.json').write_text(json.dumps(dict(stage=stage,elapsed_seconds=time.monotonic()-start,**kw),indent=2))
    source=load_manifest(ROOT/'output/research/augmentation-pilot-v2-20261102/manifest.csv')
    source=[r for r in source if r['split'] in ('train','dev')]
    target=partition(load_manifest(ROOT/'data/research/swappir/manifest.csv'))
    rows=source+target
    # Confirm every known source and identity component belongs to one split.
    assigned={}
    for r,g in zip(rows,independent_groups(rows)):
        if g in assigned and assigned[g]!=r['split']:raise ValueError('Connected group leakage')
        assigned[g]=r['split']
    checkpoint=ROOT/'output/research/augmentation-pilot-v2-20261102/A/checkpoint.pt'
    records=[{k:r[k] for k in ('sha256','label','split','dataset','source_id','identity_id')} for r in rows]
    protocol=dict(seed=42,checkpoint_sha256=fingerprint(checkpoint),code_sha256=fingerprint(__file__),
        rows=records,optimizer='Adam .02, 300 steps; L2 .01; training-only standardization; equal domain/class mass',
        counts=dict(Counter(r['dataset']+'/'+r['split']+'/'+r['label'] for r in rows)),
        limitation='Swappir repurposed from previously inspected evaluation; all new results exploratory, not untouched validation',
        success='Swappir reserved-group AUROC >= .75, balanced accuracy >= .70, fake recall >= .60; source dev balanced accuracy >= .90',
        budget='No downloads, frozen encoder only, 15 minutes extraction/fitting, less than 100 MB outputs')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));status('extracting',processed=0,total=len(rows))
    model,_=load_checkpoint(checkpoint);features=[]
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            if time.monotonic()-start>900:raise TimeoutError('15-minute extraction budget')
            batch=[]
            for row in rows[i:i+16]:
                with Image.open(row['resolved_path']) as im:batch.append(pixels(im))
            x=torch.stack(batch);x=((x+1)/2-model.imagenet_mean)/model.imagenet_std
            features.append(model.encoder(x).mean((2,3)).clone())
            if i%160==0:status('extracting',processed=min(i+16,len(rows)),total=len(rows));print(f'Features {i+len(batch)}/{len(rows)}',flush=True)
    x=torch.cat(features);y=torch.tensor([r['label']=='fake' for r in rows],dtype=torch.float32)
    # Explicit membership by position avoids using image or outcome similarity.
    domain=['openforensics']*len(source)+['swappir']*len(target)
    torch.save({'features':x,'labels':y,'rows':records},OUT/'features.pt');status('fitting')
    results={}
    for name in ('source_only','balanced_multidomain'):
        train=[i for i,r in enumerate(rows) if r['split']=='train' and (name!='source_only' or domain[i]=='openforensics')]
        head,mean,scale=fit(x[train],y[train],[domain[i] for i in train])
        with torch.no_grad():p=torch.sigmoid(head((x-mean)/scale).squeeze(1)).numpy()
        results[name]={}
        for d,s in [('openforensics','dev'),('swappir','dev'),('swappir','test')]:
            ix=[i for i,r in enumerate(rows) if domain[i]==d and r['split']==s]
            results[name][d+'/'+s]=metrics(y[ix].numpy(),p[ix],independent_groups([rows[i] for i in ix]))
        if name=='balanced_multidomain':torch.save({'head':head.state_dict(),'mean':mean,'scale':scale,'encoder_checkpoint_sha256':protocol['checkpoint_sha256'],'validated':False},OUT/'classifier.pt')
    m=results['balanced_multidomain'];t=m['swappir/test']
    supported=bool(t['auroc']>=.75 and t['balanced_accuracy']>=.70 and 1-t['fnr']>=.60 and m['openforensics/dev']['balanced_accuracy']>=.90)
    (OUT/'results.json').write_text(json.dumps(dict(results=results,criteria_met=supported,independent_validation=False),indent=2,default=float,allow_nan=False))
    lines=['# Balanced domain transfer results','','Existing inspected datasets; exploratory identity-group evaluation.','', '| Classifier | Evaluation | Accuracy | Balanced accuracy | AUROC | Fake recall | Groups |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name,parts in results.items():
        for split,m in parts.items():lines.append(f'| {name} | {split} | {m["accuracy"]:.2%} | {m["balanced_accuracy"]:.2%} | {m["auroc"]:.4f} | {1-m["fnr"]:.2%} | {m["independent_groups"]} |')
    lines+=['',f'Predeclared criteria met: {supported}.','Known Swappir donor/target identities are isolated; OpenForensics identities are unknown. Encoder previously saw OpenForensics training only. No unseen-manipulation generalization claim. Threshold fixed at 0.5; no test tuning.']
    (OUT/'report.md').write_text('\n'.join(lines));status('complete',criteria_met=supported)

if __name__=='__main__':main()
