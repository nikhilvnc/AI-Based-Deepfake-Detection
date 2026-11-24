"""Build bounded facial crops and masks directly from official ZIP archives.

Uses dataset face-segmentation polygons, not exact pixel-difference masks.
All faces from a source image stay in one split. Identity metadata is absent.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_openforensics import disk_bytes, FILES
from research.protocol import load_manifest

BUDGET = 15_000_000_000
COLUMNS = ['path','label','split','source_id','identity_id','dataset','method','mask_path',
           'original_file','annotation_id','original_width','original_height','crop_box','original_sha256']


def source_split(official, filename):
    if official == 'Train':
        return 'train'
    if official == 'Test-Dev':
        return 'test'
    # Fixed partition before labels or pixel inspection.
    return 'dev' if int(hashlib.sha256(filename.encode()).hexdigest()[:8],16) % 2 == 0 else 'calibration'


def crop_bounds(box,size,margin=.15):
    x,y,w,h = box
    if w <= 0 or h <= 0:
        raise ValueError('Invalid annotation box')
    pad = max(w,h)*margin
    return (max(0,math.floor(x-pad)),max(0,math.floor(y-pad)),
            min(size[0],math.ceil(x+w+pad)),min(size[1],math.ceil(y+h+pad)))


def intersects(bounds,box):
    x,y,w,h = box
    return min(bounds[2],x+w)>max(bounds[0],x) and min(bounds[3],y+h)>max(bounds[1],y)


def mask_for_crop(bounds,annotations,categories):
    left,top,right,bottom = bounds
    mask = Image.new('L',(right-left,bottom-top),0)
    draw = ImageDraw.Draw(mask)
    for annotation in annotations:
        if categories[annotation['category_id']] != 'fake':
            continue
        polygons = annotation['segmentation']
        if not isinstance(polygons,list):
            raise ValueError('Expected COCO polygons; RLE requires a different decoder')
        for polygon in polygons:
            if len(polygon) < 6 or len(polygon)%2:
                raise ValueError('Malformed polygon')
            draw.polygon([(polygon[i]-left,polygon[i+1]-top) for i in range(0,len(polygon),2)],fill=255)
    return mask


def prepare(root,limits,wait=False,remote=False):
    root = root.resolve()
    output = root/'prepared'
    if (output/'manifest.csv').exists():
        raise ValueError('Prepared manifest already exists; preserve it or choose a different dataset directory')
    output.mkdir(parents=True,exist_ok=True)
    reservation = 0
    if (root/'record.json').exists() and not remote:
        record = json.loads((root/'record.json').read_text(encoding='utf-8'))
        reservation = sum(f['size'] for f in record['files'] if f['key'] in FILES) + 1_000_000
    used = max(disk_bytes(root), reservation + disk_bytes(output))
    if used > BUDGET:
        raise ValueError('Dataset already exceeds 15 GB')
    counts,skipped = Counter(),Counter()
    rows,seen_crops,seen_images = [],set(),set()
    specs = [('Train','Train_part_5.zip'),('Val','Val.zip'),('Test-Dev','Test-Dev_part_2.zip')]
    for official,filename in specs:
        if wait and not (root/filename).exists():
            print(f'Waiting for checksum-verified {filename}',flush=True)
            while not (root/filename).exists():
                time.sleep(5)
        # Include files allocated by a concurrent downloader in the budget.
        used = max(disk_bytes(root), reservation + disk_bytes(output))
        with (root/f'{official}_poly.json').open(encoding='utf-8') as stream:
            data = json.load(stream)
        categories = {c['id']:c['name'].lower() for c in data['categories']}
        if set(categories.values()) != {'real','fake'}:
            raise ValueError('Unexpected category labels')
        annotations = defaultdict(list)
        for annotation in data['annotations']:
            annotations[annotation['image_id']].append(annotation)
        if remote and not (root/filename).exists():
            from research.remote_zip import RemoteZip
            record = json.loads((root/'record.json').read_text(encoding='utf-8'))
            size = next(f['size'] for f in record['files'] if f['key']==filename)
            archive_source = RemoteZip(f'https://zenodo.org/records/5528418/files/{filename}',size,root/'selected_sources'/official)
        else:
            archive_source = zipfile.ZipFile(root/filename)
        with archive_source as archive:
            members = {}
            for entry in archive.infolist():
                if not entry.is_dir() and Path(entry.filename).suffix.lower() in ('.jpg','.jpeg','.png'):
                    key = Path(entry.filename).name
                    if key in members:
                        raise ValueError('Ambiguous archive basename')
                    members[key] = entry
            available = [im for im in data['images'] if Path(im['file_name']).name in members]
            available.sort(key=lambda im:hashlib.sha256(im['file_name'].encode()).hexdigest())
            print(f'{filename}: {len(available)} annotated images available',flush=True)
            # Prefetch only candidates that can contribute to capped class quotas.
            # A modest surplus accounts for duplicate-content filtering.
            planned=Counter()
            selected=[]
            for info in available:
                split=source_split(official,info['file_name'])
                contributes=False
                for face in annotations[info['id']]:
                    label=categories[face['category_id']]
                    if planned[split,label]>=limits[split]+20 or face.get('iscrowd') or min(face['bbox'][2:])<64:continue
                    bounds=crop_bounds(face['bbox'],(info['width'],info['height']))
                    if label=='real' and any(categories[f['category_id']]=='fake' and intersects(bounds,f['bbox']) for f in annotations[info['id']]):continue
                    planned[split,label]+=1;contributes=True
                if contributes:selected.append(info)
            if remote:
                required=sum(members[Path(info['file_name']).name].file_size for info in selected)
                if disk_bytes(root)+required+sum(limits.values())*2*320*320*4 > BUDGET:
                    raise ValueError('Remote cache and worst-case crops exceed storage budget')
            def read_info(info):
                entry=members[Path(info['file_name']).name]
                if entry.file_size>30_000_000:raise ValueError('Unexpected oversized member')
                return info,archive.read(entry)
            def batches():
                if not remote:
                    for info in selected:yield read_info(info)
                else:
                    with ThreadPoolExecutor(max_workers=8) as executor:
                        for start in range(0,len(selected),16):
                            yield from executor.map(read_info,selected[start:start+16])
            for info,raw in batches():
                split = source_split(official,info['file_name'])
                if all(counts[split,label] >= limits[split] for label in ('real','fake')):
                    continue
                entry = members[Path(info['file_name']).name]
                if entry.file_size > 30_000_000:
                    raise ValueError('Unexpected oversized image member')
                original_hash = hashlib.sha256(raw).hexdigest()
                if original_hash in seen_images:
                    skipped['duplicate_source_bytes'] += 1
                    continue
                seen_images.add(original_hash)
                with Image.open(io.BytesIO(raw)) as source:
                    if source.size != (info['width'],info['height']):
                        raise ValueError('Annotation/image dimensions differ')
                    image = source.convert('RGB')
                faces = annotations[info['id']]
                for face in faces:
                    label = categories[face['category_id']]
                    if counts[split,label] >= limits[split]:
                        continue
                    if face.get('iscrowd') or min(face['bbox'][2:]) < 64:
                        skipped['crowd_or_small'] += 1
                        continue
                    bounds = crop_bounds(face['bbox'],image.size)
                    if label == 'real' and any(categories[f['category_id']]=='fake' and intersects(bounds,f['bbox']) for f in faces):
                        skipped['real_crop_overlaps_fake'] += 1
                        continue
                    crop = image.crop(bounds)
                    crop.thumbnail((320,320),Image.Resampling.LANCZOS)
                    mask = mask_for_crop(bounds,faces,categories).resize(crop.size,Image.Resampling.NEAREST)
                    if label == 'fake' and mask.getbbox() is None:
                        skipped['empty_fake_mask'] += 1
                        continue
                    key = f'{official}-{info["id"]}-{face["id"]}'
                    crop_path,mask_path = output/'crops'/f'{key}.png',output/'masks'/f'{key}.png'
                    if crop_path.exists() and mask_path.exists():
                        with Image.open(crop_path) as previous,Image.open(mask_path) as previous_mask:
                            if previous.size!=crop.size or previous_mask.size!=mask.size or ImageChops.difference(previous.convert('RGB'),crop).getbbox() or ImageChops.difference(previous_mask.convert('L'),mask).getbbox():
                                raise ValueError('Existing prepared pixels differ; preserved')
                        content,mask_content=crop_path.read_bytes(),mask_path.read_bytes()
                    else:
                        image_bytes,mask_bytes = io.BytesIO(),io.BytesIO()
                        crop.save(image_bytes,'PNG'); mask.save(mask_bytes,'PNG')
                        content = image_bytes.getvalue(); mask_content = mask_bytes.getvalue()
                    digest = hashlib.sha256(content).hexdigest()
                    if digest in seen_crops:
                        skipped['duplicate_crop'] += 1
                        continue
                    if used+len(content)+len(mask_content)+20_000_000 > BUDGET:
                        raise ValueError('Preparation would exceed 15 GB; no more files written')
                    crop_path.parent.mkdir(exist_ok=True); mask_path.parent.mkdir(exist_ok=True)
                    for path,payload in ((crop_path,content),(mask_path,mask_content)):
                        if path.exists():
                            if path.read_bytes()!=payload:raise ValueError('Existing prepared file differs; preserved')
                        else:
                            path.write_bytes(payload);used+=len(payload)
                    seen_crops.add(digest)
                    rows.append(dict(zip(COLUMNS,[f'crops/{key}.png',label,split,
                        'openforensics:'+Path(info['file_name']).stem,'','OpenForensics','face_forgery' if label=='fake' else 'real',
                        f'masks/{key}.png',info['file_name'],face['id'],info['width'],info['height'],json.dumps(bounds),original_hash])))
                    counts[split,label] += 1
                    if len(rows)%500 == 0:
                        print(f'Prepared {len(rows)} faces; dataset storage {used/1e9:.3f} GB',flush=True)
        del data,annotations
    if any(counts[split,label] < 20 for split in limits for label in ('real','fake')):
        raise ValueError(f'Insufficient classes after filtering: {counts}')
    manifest = output/'manifest.csv'
    with manifest.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=COLUMNS); writer.writeheader(); writer.writerows(rows)
    load_manifest(manifest)
    summary = {'rows':len(rows),'counts':{f'{s}/{label}':n for (s,label),n in sorted(counts.items())},
        'source_images':len({r['source_id'] for r in rows}),'skipped':dict(skipped),
        'stored_bytes':disk_bytes(root),'budget_bytes':BUDGET,'limits_per_class':limits,
        'mask_semantics':'Fake-face segmentation polygons rasterized with PIL, not exact modified-pixel masks.',
        'protocol':'Official Train -> train; official Val -> deterministic dev/calibration; official Test-Dev -> locked test. Partial archives, not full benchmark.',
        'acquisition':'Selected members via HTTP ranges with ZIP CRC32 checks' if remote else 'Complete selected archives with published MD5 checks',
        'limitations':['Identities and generator IDs are not supplied; identity-disjointness is not established.',
                       'Source image stem grouping and duplicate-byte checks cannot detect every near-duplicate or related image.',
                       'Crops use ground-truth boxes; results do not measure runtime face detection coverage.',
                       'Filtered faces >=64px, max320px crops; missing smaller faces limits representativeness.']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/research/openforensics'))
    parser.add_argument('--wait',action='store_true',help='Wait for each verified archive while downloads continue')
    parser.add_argument('--remote',action='store_true',help='Fetch only selected members of missing archives from Zenodo')
    args = parser.parse_args()
    if args.wait and args.remote:parser.error('Choose either --wait or --remote')
    prepare(args.root,{'train':3000,'dev':500,'calibration':500,'test':1000},args.wait,args.remote)
