"""Acquire the author-released archive and audit members without detector inference."""
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    metadata_path = ROOT / 'output/research/open-holdout-search-20261103/deepfaketimit-api.json'
    metadata = json.loads(metadata_path.read_text())
    item = next(f for f in metadata['files'] if f['key'] == 'DeepfakeTIMIT.tar.gz')
    if metadata['metadata']['access_right'] != 'open': raise ValueError('Release is not open')
    folder = ROOT / 'data/research/deepfaketimit'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / item['key']
    if not target.exists():
        used = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
        if used + item['size'] > 15_000_000_000: raise ValueError('Dataset budget exceeded')
        temporary = target.with_suffix('.partial')
        started = time.monotonic(); received = 0; checkpoint = 0
        url = 'https://zenodo.org/records/4068245/files/DeepfakeTIMIT.tar.gz?download=1'
        with requests.get(url, stream=True, timeout=(30, 60)) as response:
            response.raise_for_status()
            with temporary.open('wb') as f:
                for block in response.iter_content(1024 * 1024):
                    received += len(block)
                    if received > item['size']: raise ValueError('Unexpected archive size')
                    f.write(block)
                    if received - checkpoint >= 32 * 1024 * 1024:
                        print(json.dumps({'downloaded_bytes': received, 'expected_bytes': item['size']}), flush=True)
                        checkpoint = received
                    if time.monotonic() - started > 1800: raise TimeoutError('Acquisition time cap')
        if received != item['size']: raise ValueError('Incomplete archive')
        if hashlib.md5(temporary.read_bytes()).hexdigest() != item['checksum'].split(':')[1]:
            raise ValueError('Publisher MD5 mismatch')
        temporary.replace(target)
    raw_hash = hashlib.md5(target.read_bytes()).hexdigest()
    if target.stat().st_size != item['size'] or raw_hash != item['checksum'].split(':')[1]:
        raise ValueError('Existing archive differs from publisher metadata')
    members = []; notes = {}
    with tarfile.open(target, 'r:*') as archive:
        for member in archive:
            if not member.isfile(): continue
            members.append({'name': member.name, 'size': member.size})
            if member.size < 200_000 and any(x in member.name.lower() for x in ('readme', 'license', 'pair', '.txt')):
                notes[member.name] = archive.extractfile(member).read().decode('utf-8', errors='replace')
    report = {'role': 'acquisition and metadata only; no detector inference',
              'publisher_record': 'https://zenodo.org/records/4068245',
              'license_in_api': metadata['metadata'].get('license'),
              'archive_bytes': target.stat().st_size, 'publisher_md5_verified': raw_hash,
              'archive_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
              'metadata_sha256': hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
              'members': members, 'author_notes': notes, 'final_holdout_execution_enabled': False}
    path = folder / 'acquisition.json'
    if path.exists() and json.loads(path.read_text()) != report: raise ValueError('Acquisition audit changed')
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(members), 'archive_bytes': report['archive_bytes'], 'author_notes': notes}, indent=2))


if __name__ == '__main__': main()
