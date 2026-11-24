"""Train image classification and mask localization on prepared facial crops."""
import argparse
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from research.model import EvidenceDetector, pixels, resnet_weight_digest
from research.protocol import load_manifest, fingerprint
from backend.stability import probe_images
from backend.detector import REVISION


def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(getattr(args,'threads',2))
    resume = getattr(args,'resume',False)
    if args.output.exists() and not resume:
        raise ValueError('Checkpoint already exists; use --resume or a new output path')
    if resume and not args.output.exists():
        raise ValueError('No checkpoint exists to resume')
    manifest_hash = fingerprint(args.manifest)
    rows = [r for r in load_manifest(args.manifest) if r['split'] == 'train' and r['method'] != args.exclude_method]
    if {r['label'] for r in rows} != {'real', 'fake'}:
        raise ValueError('Training needs both real and fake crops')
    if not any(r['resolved_mask'] for r in rows if r['label'] == 'fake'):
        raise ValueError('Localization training requires fake manipulation masks')
    model = EvidenceDetector(args.backbone).to(args.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    config = {'backbone':args.backbone,'seed':args.seed,'augmentation':args.augment,
              'excluded_method':args.exclude_method,'batch_size':args.batch_size,'lr':args.lr,
              'manifest_sha256':manifest_hash}
    log = []
    if args.backbone == 'resnet18':
        import torchvision
        config['pretrained_sha256'] = resnet_weight_digest()
        config['preprocessing'] = 'bilinear-warp224-imagenet-normalization-v1'
        config['torchvision_version'] = str(torchvision.__version__)
    first_epoch = 0
    if resume:
        saved=torch.load(args.output,map_location=args.device,weights_only=True)
        if saved.get('training_config')!=config:
            raise ValueError('Resume configuration or manifest differs from checkpoint')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer_state'])
        log=saved['log'];first_epoch=saved['epochs']
        random.setstate(saved['python_rng_state']);torch.set_rng_state(saved['torch_rng_state'].cpu())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();prior_elapsed=log[-1].get('elapsed_seconds',0) if log else 0
    for epoch in range(first_epoch,args.epochs):
        # Canonical starting order makes epoch-boundary resumption reproducible.
        rows.sort(key=lambda r:r['sha256'])
        model.train(); random.shuffle(rows); total = 0; correct = 0
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start+args.batch_size]
            inputs, masks, known = [], [], []
            for row in batch:
                with Image.open(row['resolved_path']) as source:
                    image = source.convert('RGB')
                if args.augment and random.random() < .5:
                    image = random.choice(probe_images(image))[1]
                inputs.append(pixels(image))
                mask = np.zeros((224,224), dtype=np.float32)
                if row['resolved_mask']:
                    with Image.open(row['resolved_mask']) as source:
                        if source.size != image.size:
                            raise ValueError('Masks must match crop coordinates and dimensions')
                        mask = (np.asarray(source.convert('L').resize((224,224), Image.Resampling.NEAREST)) > 127).astype(np.float32)
                masks.append(torch.from_numpy(mask))
                known.append(row['resolved_mask'] is not None or row['label'] == 'real')
            labels = torch.tensor([r['label'] == 'fake' for r in batch], dtype=torch.float32, device=args.device)
            score, maps = model(torch.stack(inputs).to(args.device))
            loss = F.binary_cross_entropy_with_logits(score, labels)
            valid = torch.tensor(known, device=args.device)
            if valid.any():
                target = torch.stack(masks).to(args.device)[valid]
                prediction = maps[valid]
                prob = prediction.sigmoid()
                dice = 1 - ((2*(prob*target).sum((1,2))+1)/(prob.sum((1,2))+target.sum((1,2))+1)).mean()
                loss = loss + F.binary_cross_entropy_with_logits(prediction,target) + dice
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(batch)
            correct += int(((score.detach()>=0)==labels.bool()).sum())
            completed=start+len(batch)
            if start//args.batch_size % 20==0 or completed==len(rows):
                progress={'epoch':epoch+1,'target_epochs':args.epochs,'processed':completed,'samples':len(rows),
                          'mean_loss':total/completed,'train_accuracy':correct/completed,
                          'elapsed_seconds':prior_elapsed+time.perf_counter()-started}
                progress_path=args.output.with_suffix('.progress.json')
                temporary=progress_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(progress,indent=2),encoding='utf-8');temporary.replace(progress_path)
                print(json.dumps(progress),flush=True)
        log.append({'epoch': epoch+1, 'loss': total/len(rows),'train_accuracy':correct/len(rows),
                    'elapsed_seconds':prior_elapsed+time.perf_counter()-started})
        print(json.dumps(log[-1]), flush=True)
        checkpoint={'state_dict':model.state_dict(), 'backbone':args.backbone, 'seed':args.seed,
                'manifest_sha256':manifest_hash, 'pretrained_revision':REVISION if args.backbone == 'vit_adapter' else config.get('pretrained_sha256'),
                'train_sources':sorted({r['source_id'] for r in rows}),
                'train_hashes':sorted({r['sha256'] for r in rows}),
                'train_identities':sorted({i for r in rows for i in r['identity_id'].split('|') if i}),
                'augmentation':args.augment, 'excluded_method':args.exclude_method,
                'epochs':epoch+1, 'requested_epochs':args.epochs,'log':log, 'validated':False,
                'training_config':config,'optimizer_state':optimizer.state_dict(),
                'python_rng_state':random.getstate(),'torch_rng_state':torch.get_rng_state(),
                'device':args.device,'torch_version':str(torch.__version__)}
        temporary=args.output.with_suffix('.tmp')
        torch.save(checkpoint,temporary);temporary.replace(args.output)
        print(f'Saved epoch {epoch+1} checkpoint: {args.output}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backbone', choices=['vit_adapter','cnn','resnet18'], default='vit_adapter')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--exclude-method', default='')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.threads < 1:
        parser.error('epochs, batch-size, threads and lr must be positive')
    train(args)
