"""Frozen multi-method protocol and bounded durable worker."""
import sys,json,csv,time,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import load_manifest,fingerprint,independent_groups
from scripts.run_multidomain_transfer import partition
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/research/multimethod-20261102'

def reserve_hidf():
    root=ROOT/'data/research/hidf'
    fake=json.loads((root/'fake/archive-index.json').read_text())
    real=json.loads((root/'real/archive-index.json').read_text())
    lookup={Path(e['name']).stem:e for e in real['members'] if e['name'].lower().endswith('.jpg')}
    metadata={r['ID']:r for r in csv.DictReader((root/'metadata.csv').open()) if r['Img/Vid']=='Img'}
    pairs=[];seen=set()
    entries=sorted((e for e in fake['members'] if e['name'].lower().endswith('.jpg')),key=lambda e:hashlib.sha256(('hidf-final-42:'+e['name']).encode()).hexdigest())
    for e in entries:
        ids=Path(e['name']).stem.split('_')
        if len(ids)!=2 or set(ids)&seen or ids[0] not in lookup:continue
        if any(i not in metadata or metadata[i]['Age']!='Adult' for i in ids):continue
        r=lookup[ids[0]]
        if max(r['size'],e['size'])>2_000_000:continue
        pairs.append(dict(real=r['name'],fake=e['name'],source_ids=ids));seen.update(ids)
        if len(pairs)==50:break
    if len(pairs)!=50:raise ValueError('Insufficient independent HiDF pairs')
    reserve=sum(lookup[p['source_ids'][0]]['size']+next(e['size'] for e in entries if e['name']==p['fake']) for p in pairs)
    if reserve>100_000_000:raise ValueError('HiDF subset >100 MB')
    return dict(selection=pairs,reserve_bytes=reserve,record='16140829',metadata_sha256=fingerprint(root/'metadata.csv'),
        repository_sha256=fingerprint(root/'repository.json'),license='cc-by-nc-4.0',
        scope='Independent publisher/commercial-tool dataset; exact tool IDs and cross-dataset identities unknown',
        preprocessing='Largest OpenCV frontal Haar face, 20 percent margin; failures unscored and included in coverage. No fallback tuned on scores.',
        criteria='coverage >= .8; scored balanced accuracy >= .7; AUROC >= .75; fake and real recall >= .6; report unsupported files')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise ValueError('Preserve frozen experiment')
    holdout=reserve_hidf()
    original=load_manifest(ROOT/'output/research/balanced-finetune-20261102/manifest.csv')
    # Retain the established source/SimSwap partitions; retire inspected Roop as a final test.
    roop=partition(load_manifest(ROOT/'data/research/swappir-roop-holdout/manifest.csv'))
    rows=original+roop
    keys=['path','label','split','source_id','identity_id','dataset','method','mask_path']
    with (OUT/'manifest.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:r[k] for k in keys}|{'path':str(r['resolved_path']),'mask_path':str(r['resolved_mask']) if r['resolved_mask'] else ''})
    rows=load_manifest(OUT/'manifest.csv')
    p=dict(manifest=str((OUT/'manifest.csv').relative_to(ROOT)),manifest_sha256=fingerprint(OUT/'manifest.csv'),
        recipes={'A':'fixed'},epochs=3,batch_size=16,backbone='resnet18',seed=42,lr=.0001,threads=4,domain_balance=True,
        initialization='Fresh local ImageNet weights; no external checkpoint initialization',
        counts=dict(Counter(r['dataset']+'/'+r['split']+'/'+r['label'] for r in rows)),
        code={str(f.relative_to(ROOT)):fingerprint(f) for f in [Path(__file__),ROOT/'scripts/evaluate_hidf.py',ROOT/'scripts/train_augmentation_pilot.py',ROOT/'research/balanced_sampling.py']},
        holdout=holdout,budget_seconds=3600,output_budget_bytes=500000000,
        note='HiDF never enters training/dev/calibration; fixed .5 threshold, no best-epoch selection. Retired Roop evaluation now exploratory adaptation data.')
    (OUT/'protocol.json').write_text(json.dumps(p,indent=2));return p

def main():
    p=prepare();start=time.monotonic();child=None
    def status(stage,**kw):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,elapsed_seconds=time.monotonic()-start,**kw),indent=2))
    try:
        with (OUT/'execution.log').open('w') as log:
            for stage,command in [('training',['scripts/train_augmentation_pilot.py',str(OUT),'A']),('independent_evaluation',['scripts/evaluate_hidf.py'])]:
                child=subprocess.Popen([sys.executable,'-u',*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    elapsed=time.monotonic()-start
                    status(stage,child_pid=child.pid)
                    if elapsed>p['budget_seconds']:raise TimeoutError('One-hour total budget')
                    total=0
                    for f in OUT.rglob('*'):
                        try:
                            if f.is_file():total+=f.stat().st_size
                        except FileNotFoundError:pass
                    if total+150000000>p['output_budget_bytes']:raise RuntimeError('Output reserve exceeded')
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                if child.returncode:raise RuntimeError(stage+' failed; see execution.log')
                child=None
        status('complete')
    except BaseException as e:
        if child and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        status('failed',error=str(e));raise

if __name__=='__main__':main()
