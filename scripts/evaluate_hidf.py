"""Acquire a prospectively reserved independent dataset subset, then score once."""
import sys,json,hashlib,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np,cv2
from PIL import Image
from research.remote_zip import RemoteZip
from research.protocol import load_manifest,fingerprint,independent_groups
from research.model import load_checkpoint,pixels
from research.statistics import cluster_interval
from scripts.run_multidomain_transfer import metrics
from scripts.run_multimethod import ROOT,OUT

def cached_archive(label):
    cache=ROOT/'data/research/hidf'/label;j=json.loads((cache/'archive-index.json').read_text())
    return RemoteZip(j['url'],j['archive_bytes'],cache)

def crop_face(raw,cascade):
    with Image.open(io.BytesIO(raw)) as im:rgb=np.asarray(im.convert('RGB'))
    h,w=rgb.shape[:2];factor=min(1,1024/max(h,w))
    small=cv2.resize(rgb,(max(1,round(w*factor)),max(1,round(h*factor))))
    faces=cascade.detectMultiScale(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),scaleFactor=1.1,minNeighbors=5,minSize=(40,40))
    if len(faces)==0:return None
    x,y,fw,fh=max(faces,key=lambda b:b[2]*b[3]);x,y,fw,fh=[v/factor for v in (x,y,fw,fh)]
    box=(max(0,int(x-.2*fw)),max(0,int(y-.2*fh)),min(w,int(x+1.2*fw)),min(h,int(y+1.2*fh)))
    return Image.fromarray(rgb).crop(box)

def main():
    p=json.loads((OUT/'protocol.json').read_text());hold=p['holdout'];root=ROOT/'data/research/hidf'
    if (OUT/'results.json').exists():raise ValueError('Preserve completed independent evaluation')
    for path,digest in p['code'].items():
        if fingerprint(ROOT/path)!=digest:raise ValueError('Frozen code changed')
    if fingerprint(root/'metadata.csv')!=hold['metadata_sha256']:raise ValueError('Metadata changed')
    checkpoint=OUT/'A/checkpoint.pt';model,c=load_checkpoint(checkpoint)
    if c['epochs']!=3:raise ValueError('Training incomplete')
    frozen=fingerprint(checkpoint)
    (OUT/'evaluation-freeze.json').write_text(json.dumps(dict(checkpoint_sha256=frozen,threshold=.5,selection_sha256=hashlib.sha256(json.dumps(hold['selection'],sort_keys=True).encode()).hexdigest()),indent=2))
    archives={label:cached_archive(label) for label in ('real','fake')}
    entries={label:{e.filename:e for e in a.entries} for label,a in archives.items()}
    original=load_manifest(ROOT/'data/research/openforensics/prepared/manifest.csv')+load_manifest(ROOT/'data/research/swappir/manifest.csv')+load_manifest(ROOT/'data/research/swappir-roop-holdout/manifest.csv')
    banned={r['sha256'] for r in original}|{r.get('original_sha256','') for r in original}
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    if cascade.empty():raise ValueError('Face cropper unavailable')
    torch.set_num_threads(4);findings=[];raw_hashes=set();cropdir=root/'prepared';cropdir.mkdir(exist_ok=True)
    for i,pair in enumerate(hold['selection']):
        for label in ('real','fake'):
            used=sum(f.stat().st_size for f in (ROOT/'data/research').rglob('*') if f.is_file())
            if used+5_000_000>15_000_000_000:raise RuntimeError('15 GB dataset cap')
            entry=entries[label][pair[label]];raw=archives[label].read(entry);sha=hashlib.sha256(raw).hexdigest()
            if sha in banned or sha in raw_hashes:raise ValueError('Exact-byte overlap/duplicate')
            raw_hashes.add(sha);image=crop_face(raw,cascade)
            row=dict(label=label,source_id='|'.join('hidf:'+s for s in pair['source_ids']),identity_id='',original_file=pair[label],sha256=sha,score=None,
                status='unsupported_no_frontal_face' if image is None else 'scored')
            if image is not None:
                image.save(cropdir/(sha+'.png'))
                with torch.inference_mode():logits,_=model(pixels(image)[None]);row['score']=float(logits.sigmoid()[0])
            findings.append(row)
        (OUT/'independent-progress.json').write_text(json.dumps(dict(completed_pairs=i+1,total_pairs=50)))
        if (i+1)%5==0:print(f'HiDF evaluated {i+1}/50 pairs',flush=True)
    if fingerprint(checkpoint)!=frozen:raise ValueError('Checkpoint changed during evaluation')
    scored=[r for r in findings if r['score'] is not None]
    if {r['label'] for r in scored}!={'real','fake'}:raise ValueError('Insufficient scored classes')
    y=np.array([r['label']=='fake' for r in scored]);scores=np.array([r['score'] for r in scored]);g=independent_groups(scored)
    m=metrics(y,scores,g);coverage=len(scored)/len(findings)
    supported=coverage>=.8 and m['balanced_accuracy']>=.7 and m['auroc']>=.75 and 1-m['fnr']>=.6 and 1-m['fpr']>=.6
    # Internal domain checks remain descriptive; no decisions tune the reserved dataset.
    internal={};rows=load_manifest(OUT/'manifest.csv')
    for domain in sorted({r['dataset'] for r in rows}):
        part=[r for r in rows if r['dataset']==domain and r['split']=='dev'];ps=[]
        with torch.inference_mode():
            for i in range(0,len(part),16):
                batch=[]
                for r in part[i:i+16]:
                    with Image.open(r['resolved_path']) as im:batch.append(pixels(im))
                logits,_=model(torch.stack(batch));ps.extend(logits.sigmoid().tolist())
        internal[domain]=metrics(np.array([r['label']=='fake' for r in part]),np.array(ps),independent_groups(part))
    result=dict(hidf=m,coverage=coverage,scored=len(scored),total=len(findings),criteria_met=bool(supported),internal_development=internal,
        accuracy_cluster_ci=cluster_interval((scores>=.5)==y,g),checkpoint_sha256=frozen,findings=findings,
        limitations='Small sample; unknown cross-dataset identities/pretraining overlap/exact commercial generator IDs. Frontal face detection limits coverage. One seed.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2,default=float,allow_nan=False))
    text=f'# Multi-method training and independent HiDF evaluation\n\nHiDF coverage {coverage:.2%} ({len(scored)}/{len(findings)}). Scored balanced accuracy {m["balanced_accuracy"]:.2%}; AUROC {m["auroc"]:.4f}; fake recall {1-m["fnr"]:.2%}; real recall {1-m["fpr"]:.2%}.\n\nPredeclared criteria met: {supported}. No unsupported image was counted as correct. Fixed threshold .5, three epochs, no holdout tuning.\n\n| Internal development domain | Accuracy | AUROC | Fake recall |\n| --- | ---: | ---: | ---: |\n'
    for d,m in internal.items():text+=f'| {d} | {m["accuracy"]:.2%} | {m["auroc"]:.4f} | {1-m["fnr"]:.2%} |\n'
    text+='\n'+result['limitations']+' Broad deployment reliability remains unproven.\n'
    (OUT/'report.md').write_text(text)

if __name__=='__main__':main()
