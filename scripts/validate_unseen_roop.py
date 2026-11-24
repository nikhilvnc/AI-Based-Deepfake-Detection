"""Prospectively selected unseen-method evaluation; never used for fitting."""
import sys,json,csv,time,hashlib,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import Counter
import torch,numpy as np
from PIL import Image
from research.remote_zip import RemoteZip
from research.protocol import load_manifest,tokens,fingerprint,independent_groups
from research.model import load_checkpoint,pixels
from research.statistics import cluster_interval
from scripts.prepare_swappir import parse_fake,REVISION
from scripts.run_multidomain_transfer import metrics
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'data/research/swappir-roop-holdout'
OUT=ROOT/'output/research/unseen-roop-20261102'
CHECKPOINT=ROOT/'output/research/balanced-finetune-20261102/A/checkpoint.pt'

def choose(real,fake,forbidden,count=100):
    lookup={Path(e.filename).name.removesuffix('_GPEN.jpg'):e for e in real if e.filename.endswith('_GPEN.jpg')}
    chosen=[];used=set()
    for e in sorted((e for e in fake if e.filename.endswith('.jpg')),key=lambda e:hashlib.sha256(('unseen-roop-42:'+e.filename).encode()).hexdigest()):
        donor,target=parse_fake(e.filename);ids={s.rsplit('_',1)[0] for s in (donor,target)}
        if target not in lookup or ids & (forbidden|used):continue
        chosen.append((lookup[target],e,donor,target));used.update(ids)
        if len(chosen)==count:return chosen
    raise ValueError(f'Insufficient independent pairs: {len(chosen)}/{count}')

def main():
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);DEST.mkdir(parents=True,exist_ok=True)
    def status(stage,**kw):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,elapsed_seconds=time.monotonic()-start,**kw),indent=2))
    def budget():
        if time.monotonic()-start>1800:raise TimeoutError('30-minute acquisition/evaluation cap')
        if sum(p.stat().st_size for p in (ROOT/'data/research').rglob('*') if p.is_file())>15_000_000_000:raise RuntimeError('15 GB dataset budget')
    try:
        if (OUT/'protocol.json').exists():raise ValueError('Preserve frozen evaluation; do not rerun or tune')
        status('selecting');budget()
        prior=load_manifest(ROOT/'data/research/swappir/manifest.csv')
        forbidden={v.removeprefix('lfw:') for r in prior for v in tokens(r['identity_id'])}
        base=f'https://huggingface.co/datasets/Sumsub/Swappir/resolve/{REVISION}/'
        archives={'real':RemoteZip(base+'GPEN_lfw_real.zip',799857680,DEST/'real'),
                  'fake':RemoteZip(base+'GPEN_lfw_roop.zip',803419764,DEST/'fake')}
        pairs=choose(archives['real'].entries,archives['fake'].entries,forbidden)
        reserve=sum(a.file_size+b.file_size for a,b,_,_ in pairs)
        if reserve>100_000_000:raise RuntimeError('Selected images exceed 100 MB download limit')
        used=sum(p.stat().st_size for p in (ROOT/'data/research').rglob('*') if p.is_file())
        if used+reserve+5_000_000>15_000_000_000:raise RuntimeError('Insufficient approved storage')
        protocol=dict(checkpoint_sha256=fingerprint(CHECKPOINT),code_sha256=fingerprint(__file__),revision=REVISION,
            selection=[dict(real=a.filename,fake=b.filename,donor=d,target=t) for a,b,d,t in pairs],
            image_reserve_bytes=reserve,threshold=.5,training=False,
            success='accuracy >= .70, AUROC >= .75, fake recall >= .60, real recall >= .60',
            scope='Unseen Roop method, known Swappir publisher/GPEN processing; NOT independent dataset validation',
            overlap='Exclude all known identities across all 1000 previously inspected Swappir crops, plus exact stored/original bytes. OpenForensics identities unknown.',
            license='Publisher card CC BY-NC 4.0; third-party image/component terms remain applicable; research evaluation only')
        (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));status('acquiring',pairs=100,reserve_bytes=reserve)
        existing=load_manifest(ROOT/'data/research/openforensics/prepared/manifest.csv')+prior
        banned={r['sha256'] for r in existing}|{r.get('original_sha256','') for r in existing};rows=[]
        for i,(real,fake,donor,target) in enumerate(pairs):
            budget()
            for label,e in [('real',real),('fake',fake)]:
                raw=archives[label].read(e);digest=hashlib.sha256(raw).hexdigest()
                if digest in banned:raise ValueError('Exact image overlap detected')
                banned.add(digest)
                with Image.open(io.BytesIO(raw)) as im:im.load();width,height=im.size
                subjects=[target] if label=='real' else [donor,target]
                rows.append(dict(path=str(DEST/label/(hashlib.sha256(e.filename.encode()).hexdigest()+'.bin')),label=label,split='test',
                    source_id='|'.join('lfw:'+s for s in sorted(set(subjects))),identity_id='|'.join('lfw:'+s for s in sorted({s.rsplit('_',1)[0] for s in subjects})),
                    dataset='swappir_unseen_roop',method='gpen_real' if label=='real' else 'gpen_roop',mask_path='',original_file=e.filename,original_sha256=digest))
            status('acquiring',completed_pairs=i+1,total_pairs=100)
            if (i+1)%10==0:print(f'Acquired {i+1}/100 pairs',flush=True)
        with (DEST/'manifest.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        rows=load_manifest(DEST/'manifest.csv');budget();status('evaluating')
        if fingerprint(CHECKPOINT)!=protocol['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        torch.set_num_threads(4);model,ckpt=load_checkpoint(CHECKPOINT)
        known=set(ckpt['train_identities']);assert not known & set().union(*(tokens(r['identity_id']) for r in rows))
        p=[]
        with torch.inference_mode():
            for i in range(0,len(rows),16):
                budget();batch=[]
                for r in rows[i:i+16]:
                    with Image.open(r['resolved_path']) as im:batch.append(pixels(im))
                logits,_=model(torch.stack(batch));p.extend(torch.sigmoid(logits).tolist())
        y=np.array([r['label']=='fake' for r in rows]);p=np.array(p);groups=independent_groups(rows)
        m=metrics(y,p,groups);passed=m['accuracy']>=.70 and m['auroc']>=.75 and 1-m['fnr']>=.60 and 1-m['fpr']>=.60
        result=dict(metrics=m,accuracy_cluster_ci=cluster_interval((p>=.5)==y,groups),criteria_met=bool(passed),
            checkpoint_sha256=protocol['checkpoint_sha256'],predictions=[dict(sha256=r['sha256'],label=r['label'],score=float(s)) for r,s in zip(rows,p)],independent_dataset_validation=False)
        (OUT/'results.json').write_text(json.dumps(result,indent=2,default=float,allow_nan=False))
        (OUT/'report.md').write_text(f'# Unseen Roop evaluation\n\n100 real/fake pairs; known identities excluded from all previously inspected Swappir data.\n\nAccuracy: {m["accuracy"]:.2%}; AUROC: {m["auroc"]:.4f}; fake recall: {1-m["fnr"]:.2%}; real recall: {1-m["fpr"]:.2%}.\n\nPredeclared criteria met: {passed}.\n\nFixed checkpoint and threshold 0.5, no fitting. Same publisher and processing family: not independent dataset validation. Unknown OpenForensics identities and backbone pretraining overlap remain limitations.\n')
        status('complete',criteria_met=bool(passed))
    except BaseException as e:status('failed',error=str(e));raise

if __name__=='__main__':main()
