"""Audit a prepared dataset without fitting models or selecting thresholds."""
import argparse
import hashlib
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import load_manifest, fingerprint
from scripts.download_openforensics import disk_bytes, checksum


def audit(root):
    root=Path(root).resolve()
    manifest=root/'prepared/manifest.csv'
    rows=load_manifest(manifest)
    counts=Counter()
    original_splits={}
    for row in rows:
        source_hash=row.get('original_sha256')
        if source_hash:
            if source_hash in original_splits and original_splits[source_hash]!=row['split']:
                raise ValueError('Original image content occurs across splits')
            original_splits[source_hash]=row['split']
        for key in ('resolved_path','resolved_mask'):
            if row[key] is None or not row[key].is_relative_to(root):
                raise ValueError('Missing mask or dataset asset outside the dataset directory')
        with Image.open(row['resolved_path']) as image,Image.open(row['resolved_mask']) as mask:
            image.load();mask.load()
            if image.size!=mask.size or max(image.size)>320:
                raise ValueError('Invalid crop/mask dimensions')
            values=np.asarray(mask)
            if mask.mode!='L' or not np.isin(values,[0,255]).all():
                raise ValueError('Mask must be binary 0/255')
            if bool(values.any())!=(row['label']=='fake'):
                raise ValueError('Label/mask contradiction')
        counts[row['split'],row['label']]+=1
    complete_files=[]
    if (root/'record.json').exists():
        record=json.loads((root/'record.json').read_text(encoding='utf-8'))
        for entry in record['files']:
            path=root/entry['key']
            if path.exists():
                if path.stat().st_size!=entry['size'] or checksum(path)!=entry['checksum']:
                    raise ValueError(f'Official file failed checksum: {path.name}')
                complete_files.append(path.name)
    cached_members=0
    for index_path in (root/'selected_sources').glob('*/archive-index.json'):
        index=json.loads(index_path.read_text(encoding='utf-8'))
        for entry in index['members']:
            path=index_path.parent/(hashlib.sha256(entry['name'].encode()).hexdigest()+'.bin')
            if path.exists():
                raw=path.read_bytes()
                if len(raw)!=entry['size'] or zlib.crc32(raw)!=entry['crc32']:
                    raise ValueError('Selected source member failed CRC32')
                cached_members+=1
    used=disk_bytes(root)
    if used>15_000_000_000:raise ValueError('Dataset exceeds the authorized storage budget')
    report={'status':'passed','manifest_sha256':fingerprint(manifest),'samples':len(rows),
            'source_images':len({r['source_id'] for r in rows}),
            'counts':{f'{split}/{label}':n for (split,label),n in sorted(counts.items())},
            'dataset_bytes_at_audit':used,'budget_bytes':15_000_000_000,
            'complete_files_md5_verified':complete_files,'selected_source_members_crc32_verified':cached_members,
            'checks':['Source-disjoint manifest','No duplicate crop content','Assets inside dataset root',
                      'All images decode','Crop/mask dimensions match','Binary masks','Real masks empty; fake masks nonempty','Within storage budget'],
            'identity_separation_verified':False,'detector_accuracy_evaluated':False}
    (root/'prepared/audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/research/openforensics'))
    audit(parser.parse_args().root)
