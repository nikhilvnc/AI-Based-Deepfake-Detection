"""Read-only research audit; writes new diagnostic artifacts, never fits a detector."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.protocol import load_manifest, fingerprint, independent_groups
from research.reliability import predict
from research.statistics import detection_metrics, cluster_interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/research/generalization-audit-20261101'


def describe(values):
    return dict(zip(('min','median','p95','max'), map(float,np.quantile(values,[0,.5,.95,1]))))


def metrics(y, p, threshold, groups):
    y,p=np.asarray(y,int),np.asarray(p,float)
    m=detection_metrics(y,p,threshold)
    tp,fp,tn,fn=(m[k] for k in ('tp','fp','tn','fn'))
    ratio=lambda a,b: a/b if b else None
    m.update(accuracy=(tp+tn)/len(y),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
        fake_precision=ratio(tp,tp+fp),fake_recall=tp/(tp+fn),real_precision=ratio(tn,tn+fn),
        real_recall=tn/(tn+fp),real_f1=ratio(2*tn,2*tn+fp+fn),
        accuracy_group_ci=cluster_interval((p>=threshold)==y,groups),
        fake_recall_group_ci=cluster_interval((p[y==1]>=threshold),np.array(groups)[y==1]),
        real_recall_group_ci=cluster_interval((p[y==0]<threshold),np.array(groups)[y==0]))
    m['score_distributions']={str(c):describe(p[y==c]) for c in (0,1)}
    m['reliability_bins']=[]
    bins=np.minimum((p*10).astype(int),9)
    for b in range(10):
        mask=bins==b
        m['reliability_bins'].append(dict(bin=b,n=int(mask.sum()),
            mean_probability=float(p[mask].mean()) if mask.any() else None,
            fake_fraction=float(y[mask].mean()) if mask.any() else None))
    m['scores_below_1e_6']=int((p<1e-6).sum())
    m['score_histogram']={str(c):np.histogram(p[y==c],bins=np.linspace(0,1,21))[0].tolist() for c in (0,1)}
    return m


def svg_diagrams(all_metrics):
    # Standalone vector scientific figure; no browser/runtime dependency.
    panels=list(all_metrics.items()); w=1000; h=len(panels)*250
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/>']
    for index,(name,sets) in enumerate(panels):
        yy=index*250
        parts.append(f'<text x="20" y="{yy+22}" font-family="sans-serif" font-size="16">{name}: fake-probability reliability (bin counts in JSON)</text>')
        for j,(kind,m) in enumerate(sets.items()):
            x=70+j*470; y=yy+210
            parts.append(f'<path d="M{x},{y-160} V{y} H{x+300}" fill="none" stroke="black"/><path d="M{x},{y} L{x+300},{y-160}" stroke="#999" stroke-dasharray="4"/>')
            for b in m['reliability_bins']:
                if b['n']:
                    cx=x+300*b['mean_probability']; cy=y-160*b['fake_fraction']
                    parts.append(f'<circle cx="{cx}" cy="{cy}" r="5" fill="#176b9b"><title>n={b["n"]}</title></circle>')
            parts.append(f'<text x="{x}" y="{y+20}" font-family="sans-serif">{kind}; x: predicted P(fake), y: observed fake fraction</text>')
    parts.append('</svg>');(OUT/'reliability-diagrams.svg').write_text(''.join(parts))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    code={p.relative_to(ROOT).as_posix():fingerprint(p) for directory in ('backend','research','scripts','tests','frontend/src')
          for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.jsx','.js','.css')}
    (OUT/'code-fingerprints.json').write_text(json.dumps(code,indent=2))
    provenance=[]
    for protocol in (ROOT/'output/research').glob('*/protocol.json'):
        p=json.loads(protocol.read_text())
        for name,expected in p.get('frozen_files',{}).items():
            actual=fingerprint(ROOT/name)
            provenance.append(dict(protocol=protocol.parent.name,file=name,expected=expected,actual=actual,passed=actual==expected))
    assert all(r['passed'] for r in provenance)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    cases=[('CNN-source','cnn-baseline-20261031',None),('ViT-source','vit-adapter-20261031',None),
        ('ResNet-source','resnet18-imagenet-20261101',None),
        ('ViT-external','swappir-external-20261101','vit-adapter-20261031'),
        ('ResNet-external','resnet18-swappir-20261101','resnet18-imagenet-20261101')]
    reports={}
    for name,run,fit_run in cases:
        data=json.loads((ROOT/f'output/research/{run}/features.json').read_text())
        fitted=json.loads((ROOT/f'output/research/{fit_run or run}/results.json').read_text())
        assert fitted['checkpoint_sha256']==data['checkpoint_sha256']
        rows=[r for r in data['findings'] if r['split']=='test']
        groups=independent_groups(rows); y=np.array([r['label']=='fake' for r in rows],int)
        scores=np.array([r['score'] for r in rows])
        z=np.log(np.clip(scores,1e-6,1-1e-6)/np.clip(1-scores,1e-6,1-1e-6))[:,None]
        calibrated=predict(fitted['calibrator'],z)
        reports[name]={'raw':metrics(y,scores,.5,groups),'calibrated':metrics(y,calibrated,fitted['threshold'],groups)}
    (OUT/'metrics.json').write_text(json.dumps(reports,indent=2,allow_nan=False));svg_diagrams(reports)
    print('Frozen artifacts and comprehensive metrics complete',flush=True)
    all_rows=[]; profiles=defaultdict(list); pixels_seen={}; duplicates=[]
    for domain,manifest in [('OpenForensics',ROOT/'data/research/openforensics/prepared/manifest.csv'),('Swappir',ROOT/'data/research/swappir/manifest.csv')]:
        rows=load_manifest(manifest)
        for i,row in enumerate(rows):
            with Image.open(row['resolved_path']) as im:
                im.load(); fmt=im.format; quant=getattr(im,'quantization',None)
                rgb=im.convert('RGB'); arr=np.asarray(rgb)
                digest=hashlib.sha256(str(rgb.size).encode()+arr.tobytes()).hexdigest()
                if digest in pixels_seen:
                    old=pixels_seen[digest]
                    duplicates.append(dict(first=old,second=f'{domain}/{row["split"]}/{row["path"]}'))
                else:pixels_seen[digest]=f'{domain}/{row["split"]}/{row["path"]}'
                gray=cv2.cvtColor(np.asarray(rgb.resize((128,128),Image.Resampling.BILINEAR)),cv2.COLOR_RGB2GRAY).astype(np.float32)
                dct=cv2.dct(cv2.resize(gray,(32,32)))[:8,:8].ravel()[1:]
                ph=np.packbits(dct>np.median(dct)).tobytes().hex()
                spectrum=np.abs(np.fft.fftshift(np.fft.fft2(gray-gray.mean())))**2
                gy,gx=np.ogrid[-64:64,-64:64]; high=(gx*gx+gy*gy)>32**2
                residual=gray-cv2.GaussianBlur(gray,(3,3),0)
                values={'width':rgb.width,'height':rgb.height,'brightness':float(gray.mean()),
                    'sharpness':float(cv2.Laplacian(gray,cv2.CV_32F).var()),
                    'noise_residual_std':float(residual.std()),'high_frequency_fraction':float(spectrum[high].sum()/(spectrum.sum()+1e-12)),
                    'red_mean':float(arr[:,:,0].mean()),'green_mean':float(arr[:,:,1].mean()),'blue_mean':float(arr[:,:,2].mean()),
                    'jpeg_quantization_mean':float(np.mean(list(quant.values()))) if quant else None}
                profiles[f'{domain}/{row["split"]}/{row["label"]}'].append(values)
                all_rows.append(dict(domain=domain,split=row['split'],label=row['label'],path=row['path'],source_id=row['source_id'],identity_id=row['identity_id'],phash=ph,format=fmt))
            if (i+1)%2000==0:print(f'Profiled {domain} {i+1}/{len(rows)}',flush=True)
    summary={key:{f:describe([v[f] for v in values if v[f] is not None]) for f in values[0] if any(v[f] is not None for v in values)} for key,values in profiles.items()}
    # pHash exact collisions are candidate near-duplicates, not proven identical images.
    buckets=defaultdict(list)
    for row in all_rows:buckets[row['phash']].append(row)
    candidates=[v for v in buckets.values() if len({(r['domain'],r['split']) for r in v})>1]
    (OUT/'domain-profile.json').write_text(json.dumps(dict(summary=summary,decoded_pixel_duplicate_pairs=duplicates,
        exact_phash_cross_partition_candidates=candidates,images=len(all_rows),
        limitations='pHash exact-collision screen only; not identity verification or a full near-duplicate search. Noise and spectrum are proxies, not manipulation labels. PNG has no JPEG quality metadata.'),indent=2))
    with (OUT/'image-audit.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    print(f'Decoded {len(all_rows)} images; pixel duplicate pairs={len(duplicates)}, cross-partition pHash groups={len(candidates)}',flush=True)


if __name__=='__main__':run()
