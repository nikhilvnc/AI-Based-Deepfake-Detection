"""Fixed, low-cost inference diagnostics. No optimizer, BN updates or threshold fitting."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.model import load_checkpoint,pixels
from research.protocol import load_manifest,fingerprint
from backend.stability import probe_images
from backend.media import find_faces

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/research/generalization-audit-20261101'


def run():
    torch.set_num_threads(4)
    paths={'source':ROOT/'data/research/openforensics/prepared/manifest.csv','external':ROOT/'data/research/swappir/manifest.csv'}
    checkpoint=ROOT/'models/research/openforensics-resnet18-imagenet-20261101.pt'
    model,saved=load_checkpoint(checkpoint)
    before={k:v.clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    features=[]; findings=[]; activation=[]
    handle=model.encoder.register_forward_hook(lambda module,args,out:activation.append(out.detach().mean((2,3)).cpu().numpy()))
    try:
        for domain,path in paths.items():
            rows=load_manifest(path)
            for label in ('real','fake'):
                selected=[r for r in rows if r['label']==label and r['split']==('dev' if domain=='source' else 'test')][:16]
                for row in selected:
                    with Image.open(row['resolved_path']) as im: im=im.convert('RGB')
                    faces=find_faces(im)
                    variants=[('original',im),*probe_images(im)]
                    with torch.inference_mode():
                        logits,masks=model(torch.stack([pixels(v) for _,v in variants]))
                    features.append(activation.pop()[0])
                    findings.append(dict(domain=domain,label=label,path=row['path'],sha256=row['sha256'],
                        face_count=len(faces),face_area_ratio=(faces[0]['box'][2]*faces[0]['box'][3]/(im.width*im.height)) if faces else None,
                        logits=logits.tolist(),scores=logits.sigmoid().tolist(),variants=[n for n,_ in variants],
                        original_mask_mean=float(masks[0].sigmoid().mean())))
                print(f'Behavior audit {domain}/{label}: {len(findings)}/64',flush=True)
    finally:handle.remove()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    x=np.stack(features); source=np.array([r['domain']=='source' for r in findings]); y=np.array([r['label']=='fake' for r in findings])
    scale=x[source].std(0);scale[scale<1e-6]=1
    center=x[source].mean(0);z=(x-center)/scale
    distances={}
    for d in ('source','external'):
        select=np.array([r['domain']==d for r in findings])
        distances[d]=dict(class_centroid_distance=float(np.linalg.norm(z[select & y].mean(0)-z[select & ~y].mean(0))),
            median_distance_to_source_center=float(np.median(np.linalg.norm(z[select],axis=1))))
    summary={}
    for d in ('source','external'):
        part=[r for r in findings if r['domain']==d]
        summary[d]={name:dict(accuracy=float(np.mean([(r['scores'][i]>=.5)==(r['label']=='fake') for r in part])),
                fake_recall=float(np.mean([r['scores'][i]>=.5 for r in part if r['label']=='fake'])),
                median_fake_probability=float(np.median([r['scores'][i] for r in part if r['label']=='fake']))) for i,name in enumerate(part[0]['variants'])}
        ratios=[r['face_area_ratio'] for r in part if r['face_area_ratio'] is not None]
        summary[d]['face_detection']=dict(detected=len(ratios),total=len(part),median_area_ratio=float(np.median(ratios)) if ratios else None)
    report=dict(checkpoint_sha256=fingerprint(checkpoint),selection='First 16/class source dev and external test; post-test diagnostics',
        batchnorm_buffers_unchanged=True,batchnorm_buffers_finite=all(torch.isfinite(v).all().item() for v in before.values()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),summary=summary,
        embedding_distances=distances,rows=findings,limitations='Small descriptive sample. Distances are standardized using source dev only; not an OOD policy or causal explanation.')
    (OUT/'model-behavior.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(OUT/'diagnostic-embeddings.npz',embeddings=x,domain=source,label=y)
    candidates=json.loads((OUT/'domain-profile.json').read_text())['exact_phash_cross_partition_candidates']
    sheet=Image.new('RGB',(640,max(1,len(candidates))*250),'white');draw=ImageDraw.Draw(sheet)
    for i,group in enumerate(candidates):
        for j,row in enumerate(group[:2]):
            with Image.open(ROOT/'data/research/openforensics/prepared'/row['path']) as im:
                im=im.convert('RGB');im.thumbnail((310,210));sheet.paste(im,(j*320,i*250))
            draw.text((j*320,i*250+214),f'{row["split"]} {row["label"]} {Path(row["path"]).name}',fill='black')
    sheet.save(OUT/'near-duplicate-candidates.jpg')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
