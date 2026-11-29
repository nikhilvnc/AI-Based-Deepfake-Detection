"""Acquire a bounded, provenance-labeled engineering pilot; never scrape thumbnails."""
import csv
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
import numpy as np
from PIL import Image, ImageOps
from research.remote_zip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/three-class-20261128'
DATA = ROOT / 'data/three-class-20261128'
REV = '100262732989e77f38cd831d70a376a93735006a'


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fetch(url, limit=12_000_000):
    for attempt in range(4):
        try:
            with requests.get(url, timeout=(20, 60), stream=True) as r:
                r.raise_for_status()
                data = bytearray()
                for block in r.iter_content(65536):
                    data.extend(block)
                    if len(data) > limit:
                        raise ValueError('Download exceeds declared size bound')
                return bytes(data)
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(2**attempt)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        raise ValueError('Completed manifest exists; preserve it')
    # Public author records and exact revisions are retained locally.
    for name, url in {
        'synvis-card.txt': f'https://huggingface.co/datasets/retowyss/Syn-Vis-v0/resolve/{REV}/README.md',
        'stylegan-record.json': 'https://zenodo.org/api/records/18177207',
        'stylegan-readme.txt': 'https://zenodo.org/api/records/18177207/files/Read%20me.txt/content',
    }.items():
        path = DATA / name
        if not path.exists(): path.write_bytes(fetch(url))
    old = json.loads((ROOT / 'output/research/multimethod-20261102/protocol.json').read_text())
    excluded = {i for p in old['holdout']['selection'] for i in p['source_ids']}
    meta = {r['ID']: r for r in csv.DictReader((ROOT/'data/research/hidf/metadata.csv').open()) if r['Img/Vid']=='Img'}
    indexes = {k: json.loads((ROOT/f'data/research/hidf/{k}/archive-index.json').read_text()) for k in ('real','fake')}
    real = {Path(e['name']).stem:e for e in indexes['real']['members'] if e['name'].lower().endswith('.jpg')}
    pairs = []; seen = set(excluded)
    for e in sorted(indexes['fake']['members'], key=lambda e:digest(('three-class-20261128:'+e['name']).encode())):
        ids = Path(e['name']).stem.split('_')
        if len(ids)!=2 or set(ids)&seen or ids[0] not in real: continue
        if any(i not in meta or meta[i]['Age']!='Adult' for i in ids): continue
        if max(e['size'],real[ids[0]]['size'])>2_000_000: continue
        n=len(pairs)
        pairs.append({'real':real[ids[0]]['name'],'fake':e['name'],'ids':ids,
                      'split':'train' if n<80 else 'dev' if n<100 else 'test'})
        seen.update(ids)
        if len(pairs)==130: break
    if len(pairs)!=130: raise ValueError('Insufficient disjoint eligible HiDF pairs')
    # Resolve actual filenames from the public pinned repository, not guessed downloads.
    repo = json.loads(fetch('https://huggingface.co/api/datasets/retowyss/Syn-Vis-v0/revision/'+REV))
    names = [s['rfilename'] for s in repo['siblings'] if s['rfilename'].startswith('images/headshot/') and s['rfilename'].endswith('.png') and '0309' not in s['rfilename']]
    names = sorted(names,key=lambda s:digest(('three-class-20261128:'+s).encode()))[:100]
    if len(names)!=100: raise ValueError('Insufficient published synthetic files')
    protocol = {
        'purpose':'Separate engineering pilot authorized 2026-11-28; no change to frozen binary journal study',
        'classes':['real','ai_generated','deepfake'], 'seed':42,
        'google_searches':['real photograph portrait creative commons','SFHQ synthetic faces dataset','deepfake face swap dataset HiDF'],
        'acquisition_deviation':'Google results were discovery only. Rankings/thumbnails are not verified labels. Author-documented samples replace top-100 scraping.',
        'labels':'Publisher provenance, not predictions or visual guessing. Real means publisher-labeled non-face-swapped; ordinary edits cannot be excluded.',
        'hidf_pairs':pairs, 'synthetic_train_dev':names,'synvis_revision':REV,
        'fresh_test':'30 disjoint HiDF pairs plus 30 StyleGAN3 images; real/deepfake are same publisher, AI is different generator. Not an unseen Google Images benchmark.',
        'old_data':'100 real and 100 fake OpenForensics train crops, preserving original train designation; identities unknown',
        'preprocess':'EXIF transpose, RGB, bilinear 224x224, PNG for every class; whole image, no label-dependent crop',
        'duplicate_policy':'SHA256 bytes and decoded pixels; dHash distance <=4 across splits quarantines the entire connected group; screening incomplete for subtle semantic duplicates',
        'model':'Frozen existing SigLIP encoder; new 3-class linear head; weighted cross entropy, AdamW lr .01 weight_decay .001, 100 full-batch epochs, seed42; select dev macro F1 then loss',
        'baseline':'Current app screening including four probes and face detection, excluding GradCAM; ambiguous/inconclusive count as unclassified and incorrect in all-sample accuracy',
        'promotion':'Requires dev and test macro F1 >= .80, all class recalls >= .70, accuracy improvement >= .03 over baseline; additionally independent real/deepfake domain verification required. This limited pilot alone cannot activate the model.',
        'limitations':['Small convenience sample','Class-source confounding','Unknown pretraining overlap','No identity verification','Synthetic style/gender bias','No universal accuracy claim'],
    }
    p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=protocol: raise ValueError('Do not alter frozen protocol')
    else: dump(p,protocol)
    archives={k:RemoteZip(v['url'],v['archive_bytes'],DATA/k) for k,v in indexes.items()}
    entries={k:{e.filename:e for e in a.entries} for k,a in archives.items()}
    rows=[]
    def add(raw,label,split,group,source,license,evidence,member):
        sha=digest(raw); path=DATA/'originals'/(sha+'.bin'); path.parent.mkdir(exist_ok=True)
        if not path.exists(): path.write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            if min(im.size)<32: raise ValueError('Image too small')
            pixel_sha=digest(str(im.size).encode()+im.tobytes())
            im=im.resize((224,224),Image.Resampling.BILINEAR)
            a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
            dh=int(''.join('1' if x else '0' for x in (a[:,1:]>a[:,:-1]).ravel()),2)
            dst=DATA/'prepared'/(sha+'.png'); dst.parent.mkdir(exist_ok=True); im.save(dst)
        rows.append(dict(path=str(dst),label=label,split=split,group=group,source_url=source,license=license,label_evidence=evidence,member=member,sha256=sha,pixel_sha256=pixel_sha,dhash=f'{dh:016x}',prepared_sha256=digest(dst.read_bytes())))
    tasks=[(pair,label) for pair in pairs for label in ('real','fake')]
    def read_pair(task):
        pair,label=task
        return archives[label].read(entries[label][pair[label]])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,((pair,label),raw) in enumerate(zip(tasks,pool.map(read_pair,tasks))):
            add(raw,'real' if label=='real' else 'deepfake',pair['split'], 'hidf:'+ '|'.join(pair['ids']),
                'https://zenodo.org/records/16140829','CC-BY-NC-4.0','Publisher real/fake archive + paired source/donor IDs',pair[label])
            if (n+1)%20==0: print(f'HiDF pairs {(n+1)//2}/130',flush=True)
    def read_synthetic(name):
        url=f'https://huggingface.co/datasets/retowyss/Syn-Vis-v0/resolve/{REV}/{name}'
        cache=DATA/(digest(url.encode())+'.image')
        if not cache.exists(): cache.write_bytes(fetch(url))
        return cache.read_bytes()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,(name,raw) in enumerate(zip(names,pool.map(read_synthetic,names))):
            add(raw,'ai_generated','train' if n<80 else 'dev','synvis:'+Path(name).stem,
                'https://huggingface.co/datasets/retowyss/Syn-Vis-v0','Images CC0; curation CC-BY-SA-4.0','Author documents Qwen generation from synthetic originals',name)
            if (n+1)%10==0: print(f'Synthetic images {n+1}/100',flush=True)
    record=json.loads((DATA/'stylegan-record.json').read_text())
    f=next(f for f in record['files'] if f['key']=='StyleGAN3_256x256_images.zip')
    archive=RemoteZip(f['links']['self'],f['size'],DATA/'stylegan')
    selected=sorted([e for e in archive.entries if e.filename.lower().endswith(('.png','.jpg','.jpeg'))],key=lambda e:digest(('three-class-test:'+e.filename).encode()))[:30]
    if len(selected)!=30: raise ValueError('Missing external synthetic images')
    for e in selected:
        add(archive.read(e),'ai_generated','test','stylegan:'+Path(e.filename).stem,'https://zenodo.org/records/18177207','Author README explicitly permits academic research; no standardized license','Author declares fully generated StyleGAN3 images',e.filename)
    original=list(csv.DictReader((ROOT/'data/research/journal-source-v1/manifest.csv').open()))
    for label in ('real','fake'):
        eligible=sorted([r for r in original if r['split']=='train' and r['label']==label],key=lambda r:digest(r['path'].encode()))[:100]
        for r in eligible:
            add(Path(r['path']).read_bytes(),'real' if label=='real' else 'deepfake','train','openforensics:'+r['group_id'],
                'https://zenodo.org/records/5528418','CC-BY-4.0','Existing audited face_forgery manifest',r['original_file'])
    # Quarantine full groups on duplicate conflicts; do not silently relabel.
    bad=set(); duplicates=[]; seen_sha={}; seen_pixel={}
    for i,r in enumerate(rows):
        for table,key in ((seen_sha,'sha256'),(seen_pixel,'pixel_sha256')):
            previous=table.get(r[key])
            if previous is not None:
                q=rows[previous]
                if q['label']!=r['label'] or q['split']!=r['split']:
                    bad.update((q['group'],r['group']))
                duplicates.append({'a':previous,'b':i,'kind':key})
            table[r[key]]=i
        for j,q in enumerate(rows[:i]):
            if r['split']!=q['split'] and (int(r['dhash'],16)^int(q['dhash'],16)).bit_count()<=4:
                bad.update((r['group'],q['group'])); duplicates.append({'a':j,'b':i,'kind':'cross_split_dhash'})
    clean=[]; hashes=set()
    for r in rows:
        if r['group'] in bad or r['pixel_sha256'] in hashes: continue
        hashes.add(r['pixel_sha256']); clean.append(r)
    dump(OUT/'audit.json',{'acquired':len(rows),'retained':len(clean),'duplicates':duplicates,'quarantined_groups':sorted(bad),'acquired_rows':rows})
    dump(OUT/'manifest.json',clean)
    print(f'Finished: {len(clean)}/{len(rows)} images retained',flush=True)


if __name__=='__main__': main()
