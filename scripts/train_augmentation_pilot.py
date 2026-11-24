"""Isolated CPU pilot trainer with asset/code-bound epoch resumption and development logging."""
import argparse
import json
import random
import time
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.model import EvidenceDetector
from research.protocol import load_manifest,asset_fingerprint,fingerprint,tokens
from research.pilot import epoch_rows,batch_tensors,joint_loss
from research.statistics import detection_metrics


def train(manifest,output,recipe,epochs=3,batch_size=16,backbone='resnet18',seed=42,lr=1e-4,threads=4,domain_balance=False):
    torch.set_num_threads(threads);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    rows=load_manifest(manifest)
    train_rows=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    if {r['label'] for r in train_rows}!={'real','fake'}:raise ValueError('Training needs both classes')
    root=Path(__file__).resolve().parents[1]
    code={str(p.relative_to(root)):fingerprint(p) for p in [Path(__file__),root/'research/pilot.py',root/'research/model.py',root/'research/protocol.py']}
    config=dict(schema=2,backbone=backbone,recipe=recipe,seed=seed,lr=lr,weight_decay=.01,batch_size=batch_size,threads=threads,
        manifest_sha256=fingerprint(manifest),assets_sha256=asset_fingerprint(rows),code=code,torch_version=str(torch.__version__),device='cpu')
    if domain_balance:
        from research.balanced_sampling import balanced_epoch
        config.update(domain_balance=True,sampler_sha256=fingerprint(root/'research/balanced_sampling.py'))
    if backbone=='resnet18':
        from research.model import resnet_weight_digest
        config['initial_sha256']=resnet_weight_digest()
    output.parent.mkdir(parents=True,exist_ok=True)
    model=EvidenceDetector(backbone);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    first=0;history=[];prior=0
    if output.exists():
        old=torch.load(output,map_location='cpu',weights_only=True)
        if old['training_config']!=config:raise ValueError('Resume configuration, code or asset content differs')
        model.load_state_dict(old['state_dict']);opt.load_state_dict(old['optimizer_state'])
        first=old['epochs'];history=old['log'];prior=history[-1]['elapsed_seconds']
        torch.set_rng_state(old['torch_rng_state']);random.setstate(old['python_rng_state'])
        state=old['numpy_rng_state'];np.random.set_state((state[0],np.array(state[1],dtype=np.uint32),state[2],state[3],state[4]))
    start=time.perf_counter()
    for epoch in range(first,epochs):
        model.train();total=0;correct=0;components={'classification':0.,'mask_bce':0.,'dice':0.};norms=[]
        ordered=balanced_epoch(train_rows,seed,epoch) if domain_balance else epoch_rows(train_rows,seed,epoch)
        rng=random.Random(seed+2003*epoch+7)
        for offset in range(0,len(ordered),batch_size):
            batch=ordered[offset:offset+batch_size]
            x,y,m,k=batch_tensors(batch,recipe,rng);scores,maps=model(x);loss,parts=joint_loss(scores,maps,y,m,k)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad();loss.backward()
            norm=torch.sqrt(sum(p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None))
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
            norms.append(float(norm));opt.step();total+=float(loss.detach())*len(batch)
            correct+=int(((scores.detach()>=0)==y.bool()).sum())
            for name,value in parts.items():components[name]+=value*len(batch)
            if offset//batch_size%20==0:
                progress=dict(epoch=epoch+1,target_epochs=epochs,processed=offset+len(batch),samples=len(ordered),recipe=recipe,elapsed_seconds=prior+time.perf_counter()-start)
                output.with_suffix('.progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
        model.eval();dev_loss=0;ys=[];ps=[]
        with torch.inference_mode():
            for offset in range(0,len(dev),batch_size):
                batch=dev[offset:offset+batch_size];x,y,m,k=batch_tensors(batch)
                scores,maps=model(x);loss,_=joint_loss(scores,maps,y,m,k)
                dev_loss+=float(loss)*len(batch);ys+=y.tolist();ps+=scores.sigmoid().tolist()
        bn=[m for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d)]
        entry=dict(epoch=epoch+1,loss=total/len(ordered),train_accuracy=correct/len(ordered),
            loss_components={n:v/len(ordered) for n,v in components.items()},gradient_norm_mean=float(np.mean(norms)),
            development_loss=dev_loss/len(dev) if dev else None,development_metrics=detection_metrics(ys,ps) if dev else None,
            bn_running_variance_min=min(float(b.running_var.min()) for b in bn) if bn else None,
            elapsed_seconds=prior+time.perf_counter()-start)
        if entry['development_metrics']:
            entry['development_metrics']['threshold_status']='Fixed 0.5 development diagnostic'
        # Metrics may contain NumPy scalars; checkpoint metadata must remain
        # loadable with torch.load(weights_only=True), without allowlisting.
        entry=json.loads(json.dumps(entry,allow_nan=False))
        history.append(entry);state=np.random.get_state()
        saved=dict(state_dict=model.state_dict(),backbone=backbone,epochs=epoch+1,training_config=config,optimizer_state=opt.state_dict(),log=history,
            manifest_sha256=config['manifest_sha256'],train_sources=sorted(set().union(*(tokens(r['source_id']) for r in train_rows))),
            train_hashes=sorted(r['sha256'] for r in train_rows),train_identities=sorted(set().union(*(tokens(r['identity_id']) for r in train_rows))),
            python_rng_state=random.getstate(),torch_rng_state=torch.get_rng_state(),
            numpy_rng_state=[state[0],state[1].tolist(),state[2],state[3],state[4]],
            validated=False,seed=seed,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        temporary=output.with_suffix('.tmp');torch.save(saved,temporary);temporary.replace(output)
        output.with_suffix('.progress.json').write_text(json.dumps(entry|{'state':'epoch_saved'},indent=2))
        print(json.dumps(entry),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_dir',type=Path);parser.add_argument('arm',choices=['A','B'])
    args=parser.parse_args();p=json.loads((args.run_dir/'protocol.json').read_text());root=Path(__file__).resolve().parents[1]
    train(root/p['manifest'],args.run_dir/args.arm/'checkpoint.pt',p['recipes'][args.arm],p['epochs'],p['batch_size'],p['backbone'],p['seed'],p['lr'],p['threads'],p.get('domain_balance',False))
