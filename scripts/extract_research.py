"""Extract aligned localization/probe features from a trained research model."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from research.model import pixels, load_checkpoint
from research.protocol import fingerprint, load_manifest, tokens, asset_fingerprint
from backend.media import quality_indicators
from backend.stability import probe_images, concentration


def extract(args):
    torch.set_num_threads(2)
    checkpoint_hash=fingerprint(args.checkpoint);manifest_hash=fingerprint(args.manifest)
    metadata={'schema':1,'checkpoint_sha256':checkpoint_hash,'manifest_sha256':manifest_hash,
              'probe_version':'jpeg75-jpeg50-resize50-blur07-v1'}
    rows = [r for r in load_manifest(args.manifest) if r['split'] != 'train']
    if not rows:
        raise ValueError('No held-out samples to extract')
    raw_logits = getattr(args,'raw_logits',False)
    if raw_logits:
        metadata.update(schema=2,assets_sha256=asset_fingerprint(rows),
            extractor_sha256=fingerprint(Path(__file__)),
            model_code_sha256=fingerprint(Path(__file__).resolve().parents[1]/'research/model.py'))
    partial=args.output.with_suffix('.partial.json')
    resume=getattr(args,'resume',False)
    saved=None
    complete=False
    for path in (args.output,partial):
        if path.exists():
            if not resume:raise ValueError('Feature output exists; use --resume or choose a new output path')
            saved=json.loads(path.read_text(encoding='utf-8'))
            if any(saved.get(k)!=v for k,v in metadata.items()):
                raise ValueError('Feature checkpoint, manifest or probe configuration differs')
            if path==args.output:
                if len(saved.get('findings',[]))!=len(rows) or any(
                    any(a.get(k)!=b.get(k) for k in ('sha256','path','label','split','source_id','identity_id'))
                    for a,b in zip(saved['findings'],rows)):
                    raise ValueError('Completed features do not match current manifest assets')
                complete=True
            break
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    output=saved['findings'] if saved else []
    if len(output)>len(rows) or any(any(a.get(k)!=b.get(k) for k in ('sha256','path','label','split','source_id','identity_id')) for a,b in zip(output,rows)):
        raise ValueError('Partial feature order does not match manifest')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    training_sources=set().union(*(tokens(s) for s in checkpoint['train_sources']))
    training_identities=set().union(*(tokens(s) for s in checkpoint['train_identities']))
    for row in rows:
        if (tokens(row['source_id']) & training_sources or row['sha256'] in checkpoint['train_hashes']
                or tokens(row['identity_id']) & training_identities):
            raise ValueError('Evaluation sample overlaps checkpoint training data')
    if complete:
        print('Feature extraction already complete and validated',flush=True)
        return
    for row in rows[len(output):]:
        started = time.perf_counter()
        with Image.open(row['resolved_path']) as source:
            image = source.convert('RGB')
        variants = [('original',image),*probe_images(image)]
        with torch.inference_mode():
            logits, maps = model(torch.stack([pixels(im) for _,im in variants]).to(args.device))
            scores, maps = logits.sigmoid().cpu().numpy(), maps.sigmoid().cpu().numpy()
        base = maps[0].ravel()
        similarities = []
        for variant in maps[1:]:
            other = variant.ravel()
            similarities.append(float(np.clip(np.dot(base,other)/(np.linalg.norm(base)*np.linalg.norm(other)),0,1))
                                if max(base) >= .5 and other.max() >= .5 else None)
        valid = [v for v in similarities if v is not None]
        quality = quality_indicators(image,[0,0,*image.size])
        score = float(scores[0])
        finding = {k:v for k,v in row.items() if not k.startswith('resolved')}
        finding.update(score=score, mean_score=float(scores.mean()), probe_scores=scores.tolist(),
                       features={'confidence':abs(score-.5)*2, 'face_size':min(image.size),
                                 'sharpness':float(np.log1p(quality['sharpness_224'])),
                                 'dark_fraction':quality['dark_fraction'],'bright_fraction':quality['bright_fraction'],
                                 'prediction_std':float(scores.std()), 'map_alignment':float(np.mean(valid)) if valid else 0.,
                                 'map_missing':float(not valid),'concentration':concentration(maps[0]) or 0.},
                       map_similarities=similarities, elapsed_seconds=time.perf_counter()-started,
                       evidence_type='predicted manipulation mask; unvalidated')
        if raw_logits:
            finding.update(logit=float(logits[0].cpu()),probe_logits=logits.cpu().tolist())
        if row['resolved_mask'] or row['label'] == 'real':
            truth = np.zeros((224,224),bool)
            if row['resolved_mask']:
                with Image.open(row['resolved_mask']) as mask:
                    if mask.size != image.size:
                        raise ValueError('Mask and crop dimensions differ')
                    truth = np.asarray(mask.convert('L').resize((224,224),Image.Resampling.NEAREST)) > 127
            predicted = maps[0] >= .5
            intersection = int((truth & predicted).sum()); union = int((truth | predicted).sum())
            finding['localization'] = {'iou':intersection/union if union else 1.,
                                       'dice':2*intersection/(truth.sum()+predicted.sum()) if truth.any() or predicted.any() else 1.}
        output.append(finding)
        if len(output)%100==0 or len(output)==len(rows):
            temporary=partial.with_suffix('.tmp')
            temporary.write_text(json.dumps(metadata|{'findings':output},allow_nan=False),encoding='utf-8')
            temporary.replace(partial)
            print(f'Extracted and saved {len(output)}/{len(rows)}',flush=True)
    partial.replace(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--raw-logits',action='store_true',help='Schema 2: raw logits plus asset/code fingerprints')
    extract(parser.parse_args())
