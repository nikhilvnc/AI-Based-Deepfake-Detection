"""Freeze a bounded v2 pilot manifest without changing original data or splits."""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import load_manifest,independent_groups,tokens,asset_fingerprint,fingerprint

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'output/research/augmentation-pilot-v2-20261102'
SOURCE=ROOT/'data/research/openforensics/prepared/manifest.csv'


def select_groups(rows,maximum,per_class,seed=42):
    grouped=defaultdict(list)
    for row,group in zip(rows,independent_groups(rows)):grouped[group].append(row)
    ordered=sorted(grouped.values(),key=lambda g:hashlib.sha256((str(seed)+min(r['sha256'] for r in g)).encode()).hexdigest())
    selected=[];counts=Counter()
    for group in ordered:
        extra=Counter(r['label'] for r in group)
        if len(selected)+len(group)>maximum or any(counts[k]+n>per_class for k,n in extra.items()):continue
        selected.extend(group);counts.update(extra)
    if set(counts)!={'real','fake'}:raise ValueError('Insufficient pilot classes')
    return selected


def prepare():
    if (RUN/'protocol.json').exists():raise ValueError('Preserve existing pilot protocol')
    RUN.mkdir(parents=True,exist_ok=True)
    rows=load_manifest(SOURCE)
    candidates=json.loads((ROOT/'output/research/generalization-audit-20261101/near-duplicate-screen.json').read_text())['candidates']
    related=[c for c in candidates if {c['first']['split'],c['second']['split']}=={'dev','calibration'}]
    sources=set().union(*(tokens(c[side]['source_id']) for c in related for side in ('first','second')))
    quarantined=[r for r in rows if tokens(r['source_id']) & sources]
    # Exclude all connected source/identity members of implicated families.
    groups=independent_groups(rows)
    bad={g for r,g in zip(rows,groups) if tokens(r['source_id']) & sources}
    clean=[r for r,g in zip(rows,groups) if g not in bad]
    quarantined=[r for r,g in zip(rows,groups) if g in bad]
    # Verify cached original source bytes and make a review sheet (no download).
    cache=ROOT/'data/research/openforensics/selected_sources/Val'
    index=json.loads((cache/'archive-index.json').read_text())
    members={Path(e['name']).name:e for e in index['members']}
    review=[];sheet=Image.new('RGB',(800,len(related)*260),'white');draw=ImageDraw.Draw(sheet)
    by_path={r['path']:r for r in rows}
    for i,c in enumerate(related):
        for j,side in enumerate(('first','second')):
            row=by_path[c[side]['path']]; entry=members[Path(row['original_file']).name]
            path=cache/(hashlib.sha256(entry['name'].encode()).hexdigest()+'.bin')
            assert fingerprint(path)==row['original_sha256']
            with Image.open(path) as im:
                im=im.convert('RGB');im.thumbnail((390,230));sheet.paste(im,(j*400,i*260))
            draw.text((j*400,i*260+232),row['split']+' '+row['label']+' '+row['original_file'],fill='black')
            review.append({'crop':row['path'],'source_id':row['source_id'],'original_sha256':row['original_sha256'],'cached_source':str(path.relative_to(ROOT))})
    sheet.save(RUN/'original-source-review.jpg')
    train=select_groups([r for r in clean if r['split']=='train'],2000,1000)
    dev=select_groups([r for r in clean if r['split']=='dev'],200,100)
    calibration=[r for r in clean if r['split']=='calibration']
    external=load_manifest(ROOT/'data/research/swappir/manifest.csv')
    selected=train+dev+calibration+external
    columns=['path','label','split','source_id','identity_id','dataset','method','mask_path']
    manifest=RUN/'manifest.csv'
    with manifest.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in selected:
            writer.writerow({k:row[k] for k in columns}|{'path':str(row['resolved_path']),'mask_path':str(row['resolved_mask']) if row['resolved_mask'] else ''})
    prepared=load_manifest(manifest)
    provenance={'source_manifest_sha256':fingerprint(SOURCE),'quarantined_rows':[r['path'] for r in quarantined],
        'quarantined_sources':sorted(sources),'original_review':review,'counts':dict(Counter(r['split']+'/'+r['label'] for r in prepared)),
        'source_test_included':False,'identity_separation':'Unknown OpenForensics identities; not proven',
        'selection':'Whole connected groups; deterministic seed 42 SHA order; <=1000 training/class and <=100 development/class',
        'source_family_review':'Conservative quarantine of both source families for three visually supported pairs; no identity inference'}
    (RUN/'preparation.json').write_text(json.dumps(provenance,indent=2))
    code={p.relative_to(ROOT).as_posix():fingerprint(p) for folder in ('research','scripts') for p in (ROOT/folder).glob('*.py')}
    protocol={'schema':2,'experiment_id':RUN.name,'approval':'User approved safeguards and two-arm pilot on 2026-11-02',
        'manifest':str(manifest.relative_to(ROOT)),'manifest_sha256':fingerprint(manifest),'assets_sha256':asset_fingerprint(prepared),
        'backbone':'resnet18','initial_weights':'models/imagenet/resnet18-f37072fd.pth',
        'initial_sha256':fingerprint(ROOT/'models/imagenet/resnet18-f37072fd.pth'),
        'epochs':3,'batch_size':16,'lr':1e-4,'weight_decay':.01,'seed':42,'threads':4,
        'recipes':{'A':'fixed','B':'mild'},'budget_seconds':5400,'budget_bytes':1_000_000_000,
        'code_fingerprints':code,'counts':provenance['counts'],
        'success':{'corrupted_dev_balanced_accuracy_gain':.02,'clean_dev_fake_recall_max_drop':.02,'paired_cluster_ci_lower_gt':0},
        'calibration':'Source calibration raw-logit logistic, F1 threshold; separate dev correctness fit; no external tuning',
        'external':'Inspected Swappir exploratory only; no untouched final holdout',
        'model_selection':'Only final three-epoch development panel determines recipe support; no epoch selection on external data'}
    (RUN/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':prepare()
