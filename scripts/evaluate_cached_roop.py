"""Offline completion of the frozen Roop protocol after acquisition timed out."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from PIL import Image
from research.protocol import load_manifest,tokens,fingerprint,independent_groups
from research.model import load_checkpoint,pixels
from research.statistics import cluster_interval
from scripts.run_multidomain_transfer import metrics
from scripts.validate_unseen_roop import OUT,DEST,CHECKPOINT,ROOT

def verify(rows,protocol,prior):
    expected=[(s[label],label,s['donor'],s['target']) for s in protocol['selection'] for label in ('real','fake')]
    if len(rows)!=200 or len(expected)!=len(rows):raise ValueError('Incomplete evaluation')
    forbidden=set().union(*(tokens(r['identity_id']) for r in prior))
    for row,(name,label,donor,target) in zip(rows,expected):
        subjects=[target] if label=='real' else [donor,target]
        ids={'lfw:'+s.rsplit('_',1)[0] for s in subjects}
        sources={'lfw:'+s for s in subjects}
        if (row['original_file']!=name or row['label']!=label or row['split']!='test'
            or tokens(row['identity_id'])!=ids or tokens(row['source_id'])!=sources
            or row['sha256']!=row['original_sha256'] or ids & forbidden):raise ValueError('Frozen selection or identity mismatch')

def main():
    start=time.monotonic();protocol=json.loads((OUT/'protocol.json').read_text())
    if (OUT/'results.json').exists():raise ValueError('Preserve completed evaluation')
    old=json.loads((OUT/'status.json').read_text())
    if old['stage']!='failed' or '30-minute' not in old.get('error',''):raise ValueError('Not an acquisition-timeout recovery')
    if fingerprint(CHECKPOINT)!=protocol['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    if fingerprint(ROOT/'scripts/validate_unseen_roop.py')!=protocol['code_sha256']:raise ValueError('Original protocol code changed')
    rows=load_manifest(DEST/'manifest.csv');prior=load_manifest(ROOT/'data/research/swappir/manifest.csv');verify(rows,protocol,prior)
    previous=load_manifest(ROOT/'data/research/openforensics/prepared/manifest.csv')+prior
    banned={r['sha256'] for r in previous}|{r.get('original_sha256','') for r in previous}
    if any(r['sha256'] in banned for r in rows):raise ValueError('Exact image overlap')
    (OUT/'offline-completion.json').write_text(json.dumps(dict(reason='Acquisition exhausted original deadline before scoring; user requested continuation',original_status=old,
        evaluation_budget_seconds=300,code_sha256=fingerprint(__file__),manifest_sha256=fingerprint(DEST/'manifest.csv'),new_downloads=False),indent=2))
    torch.set_num_threads(4);model,c=load_checkpoint(CHECKPOINT)
    if set(c['train_hashes']) & {r['sha256'] for r in rows}:raise ValueError('Train overlap')
    if set(c['train_identities']) & set().union(*(tokens(r['identity_id']) for r in rows)):raise ValueError('Train identity overlap')
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            if time.monotonic()-start>300:raise TimeoutError('Offline evaluation budget')
            batch=[]
            for r in rows[i:i+16]:
                with Image.open(r['resolved_path']) as im:batch.append(pixels(im))
            logits,_=model(torch.stack(batch));scores.extend(torch.sigmoid(logits).tolist())
    y=np.array([r['label']=='fake' for r in rows]);p=np.array(scores);g=independent_groups(rows)
    m=metrics(y,p,g);passed=m['accuracy']>=.7 and m['auroc']>=.75 and 1-m['fnr']>=.6 and 1-m['fpr']>=.6
    result=dict(metrics=m,accuracy_cluster_ci=cluster_interval((p>=.5)==y,g),criteria_met=bool(passed),checkpoint_sha256=protocol['checkpoint_sha256'],
        predictions=[dict(sha256=r['sha256'],label=r['label'],score=float(s)) for r,s in zip(rows,p)],independent_dataset_validation=False)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,default=float,allow_nan=False))
    (OUT/'report.md').write_text(f'# Unseen Roop evaluation\n\n100 new real/fake pairs, 100 independent known-identity groups. No fitting or threshold changes.\n\nAccuracy: {m["accuracy"]:.2%}; AUROC: {m["auroc"]:.4f}; fake recall: {1-m["fnr"]:.2%}; real recall: {1-m["fpr"]:.2%}.\n\nClustered accuracy interval: {result["accuracy_cluster_ci"]}. Predeclared criteria met: {passed}.\n\nKnown identities from all prior Swappir data and exact stored/original image bytes excluded. Same publisher and GPEN processing: not independent dataset validation. OpenForensics identities and backbone pretraining overlap unknown.\n\nAcquisition exceeded its deadline. This separate offline completion used cached data and preserved the original checkpoint, sample selection, threshold and criteria.\n')
    (OUT/'status.json').write_text(json.dumps(dict(stage='complete',criteria_met=bool(passed),offline_evaluation_seconds=time.monotonic()-start),indent=2))
    print((OUT/'report.md').read_text())

if __name__=='__main__':main()
