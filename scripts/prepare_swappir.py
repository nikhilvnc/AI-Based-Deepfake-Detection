"""Acquire 500 deterministic paired GPEN LFW/SimSwap examples for external testing."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.remote_zip import RemoteZip
from research.protocol import load_manifest, fingerprint

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/research/swappir'
REVISION = '02bf824fdd87577979105718d066d30aae780dca'
ARCHIVES = {'real': ('GPEN_lfw_real.zip', 799857680),
            'fake': ('GPEN_lfw_SimSwap.zip', 794014821)}
BUDGET = 15_000_000_000


def parse_fake(name):
    match = re.fullmatch(r'(?:male|female)_(.+_\d+)_TO_(.+_\d+)_GPEN\.jpg', Path(name).name)
    if not match:
        raise ValueError(f'Unrecognized swap filename: {name}')
    return match.groups()


def select_pairs(real_entries, fake_entries, count=500):
    real = {Path(e.filename).name.removesuffix('_GPEN.jpg'): e for e in real_entries
            if e.filename.endswith('_GPEN.jpg')}
    selected, targets = [], set()
    candidates = sorted((e for e in fake_entries if e.filename.endswith('.jpg')),
        key=lambda e: hashlib.sha256(('veritrace-external-42:' + e.filename).encode()).hexdigest())
    for entry in candidates:
        donor, target = parse_fake(entry.filename)
        if target in real and target not in targets:
            selected.append((real[target], entry, donor, target))
            targets.add(target)
        if len(selected) == count:
            return selected
    raise ValueError('Insufficient unique target pairs')


def prepare():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = DEST / 'manifest.csv'
    if manifest.exists():
        rows = load_manifest(manifest)
        audit = json.loads((DEST / 'audit.json').read_text())
        if len(rows) != 1000 or fingerprint(manifest) != audit['manifest_sha256']:
            raise ValueError('Completed manifest differs from audit')
        print('External manifest already complete', flush=True)
        return
    archives = {label: RemoteZip(f'https://huggingface.co/datasets/Sumsub/Swappir/resolve/{REVISION}/{name}',
                 size, DEST / label) for label, (name, size) in ARCHIVES.items()}
    pairs = select_pairs(archives['real'].entries, archives['fake'].entries)
    used = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
    reserve = sum(a.file_size + b.file_size for a, b, _, _ in pairs) + 5_000_000
    if used + reserve > BUDGET:
        raise ValueError('External selection exceeds combined 15 GB dataset budget')
    existing = load_manifest(ROOT / 'data/research/openforensics/prepared/manifest.csv')
    forbidden = {r['sha256'] for r in existing} | {r.get('original_sha256', '') for r in existing}
    rows, hashes = [], set()
    for index, (real, fake, donor, target) in enumerate(pairs):
        for label, entry in [('real', real), ('fake', fake)]:
            raw = archives[label].read(entry)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in forbidden or digest in hashes:
                raise ValueError('Duplicate or OpenForensics-overlapping bytes; protocol requires review')
            hashes.add(digest)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                width, height = image.size
                if min(width, height) < 64:
                    raise ValueError('Unexpected small image')
            path = Path(label) / (hashlib.sha256(entry.filename.encode()).hexdigest() + '.bin')
            sources = [target] if label == 'real' else [donor, target]
            identities = sorted({s.rsplit('_', 1)[0] for s in sources})
            rows.append(dict(path=path.as_posix(), label=label, split='test',
                source_id='|'.join('lfw:' + s for s in sorted(set(sources))),
                identity_id='|'.join('lfw:' + s for s in identities), dataset='swappir_gpen_lfw',
                method='gpen_real' if label == 'real' else 'gpen_simswap', mask_path='',
                original_file=entry.filename, original_sha256=digest,
                original_width=width, original_height=height))
        if (index + 1) % 25 == 0:
            print(f'Acquired and CRC-verified {index + 1}/500 external pairs', flush=True)
    temporary = manifest.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    load_manifest(temporary)
    total = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
    if total > BUDGET:
        raise ValueError('Combined storage budget exceeded')
    audit = dict(samples=len(rows), real=500, fake=500, revision=REVISION,
        manifest_sha256=fingerprint(temporary), combined_dataset_bytes=total,
        verification='Selected ZIP members CRC32 and decoded images; full archive hashes not verified',
        overlap='No exact stored-byte overlap with OpenForensics; prior backbone overlap and near duplicates unknown',
        preprocessing='Dataset-provided GPEN portraits; model resizes to 224; no new face detector or mask labels')
    (DEST / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    temporary.replace(manifest)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    prepare()
