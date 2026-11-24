"""Download a checksum-verified OpenForensics subset under a hard disk budget."""
import argparse
import hashlib
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

RECORD = 'https://zenodo.org/api/records/5528418'
FILES = ['readme.txt', 'Train_poly.json', 'Val_poly.json', 'Test-Dev_poly.json',
         'Train_part_5.zip', 'Val.zip', 'Test-Dev_part_2.zip']


def disk_bytes(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def checksum(path):
    digest = hashlib.md5()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return 'md5:' + digest.hexdigest()


def parallel_download(root, name, size, budget, workers=8, block_size=8*1024*1024):
    """Bounded range writes into one preallocated file, with a resumable journal."""
    part = root/(name+'.part')
    journal = root/(name+'.ranges.json')
    if journal.exists():
        state = json.loads(journal.read_text())
        if state['size'] != size or part.stat().st_size != size:
            raise ValueError('Range journal/file mismatch')
        block_size = state['block_size']
    else:
        prefix = part.stat().st_size if part.exists() else 0
        if prefix > size or disk_bytes(root)+size-prefix+1_000_000 > budget:
            raise ValueError('Insufficient dataset budget for range download')
        state = {'size':size,'prefix':prefix,'block_size':block_size,'completed':[]}
        with part.open('ab') as stream:
            stream.truncate(size)
        journal.write_text(json.dumps(state),encoding='utf-8')
    lock = threading.Lock()
    ranges = [(start,min(start+block_size,size)-1) for start in range(state['prefix'],size,block_size)]
    done = set(state['completed'])
    initial = state['prefix']+sum(end-start+1 for start,end in ranges if start in done)
    progress = [initial,time.monotonic(),time.monotonic()]
    def fetch(bounds):
        start,end = bounds
        if start in done:
            return
        for attempt in range(6):
            try:
                # Range-specific query prevents a caching proxy reusing another range.
                url = f'https://zenodo.org/records/5528418/files/{name}?download=1&range_start={start}'
                with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(30,60)) as reply:
                    reply.raise_for_status()
                    if reply.status_code != 206 or reply.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Server did not return the exact requested byte range')
                    content = bytearray()
                    for block in reply.iter_content(1024*1024):
                        content.extend(block)
                        if len(content) > end-start+1:
                            raise ValueError('Oversized range response')
                    if len(content) != end-start+1:
                        raise requests.ConnectionError('Short range response')
                with part.open('r+b') as stream:
                    stream.seek(start); stream.write(content); stream.flush()
                with lock:
                    done.add(start); state['completed'] = sorted(done)
                    temporary = journal.with_suffix('.tmp')
                    temporary.write_text(json.dumps(state),encoding='utf-8'); temporary.replace(journal)
                    progress[0] += len(content)
                    now = time.monotonic()
                    if now-progress[1] > 20:
                        print(f'{name}: {progress[0]/1e9:.3f}/{size/1e9:.3f} GB; {(progress[0]-initial)/(now-progress[2])/1e6:.1f} MB/s (parallel)',flush=True)
                        progress[1] = now
                return
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt,20))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch,bounds) for bounds in ranges]
        for future in as_completed(futures):
            future.result()


def download(root, budget=15_000_000_000, selected=FILES):
    root.mkdir(parents=True, exist_ok=True)
    response = requests.get(RECORD, timeout=30)
    response.raise_for_status()
    record = response.json()
    files = {f['key']:f for f in record['files']}
    total = sum(files[name]['size'] for name in selected)
    if total + 2_000_000_000 > budget:
        raise ValueError('Selected archives plus 2 GB preparation reserve exceed budget')
    (root/'record.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(f'Archives and annotations: {total/1e9:.3f} GB; hard dataset budget: {budget/1e9:.1f} GB', flush=True)
    for name in selected:
        item = files[name]
        target = root/name
        part = root/(name+'.part')
        if target.exists():
            if target.stat().st_size == item['size'] and checksum(target) == item['checksum']:
                print(f'Already verified {name}', flush=True)
                continue
            raise ValueError(f'Existing file failed checksum: {target}')
        if item['size'] > 1_000_000_000:
            parallel_download(root,name,item['size'],budget)
            if checksum(part) != item['checksum']:
                raise ValueError(f'Checksum mismatch: {name}')
            part.rename(target)
            (root/(name+'.ranges.json')).unlink(missing_ok=True)
            print(f'Verified {name}',flush=True)
            continue
        for attempt in range(8):
            offset = part.stat().st_size if part.exists() else 0
            if offset == item['size']:
                break
            if offset > item['size']:
                raise ValueError('Partial file exceeds published size')
            if disk_bytes(root) + item['size'] - offset > budget:
                raise ValueError('Dataset storage budget would be exceeded')
            try:
                url = f'https://zenodo.org/records/5528418/files/{name}?download=1'
                headers = {'Range':f'bytes={offset}-'} if offset else {}
                with requests.get(url, headers=headers, stream=True, timeout=(30,60)) as reply:
                    reply.raise_for_status()
                    if offset and (reply.status_code != 206 or not reply.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                        raise ValueError('Server refused exact resume range; partial file preserved')
                    started = last = time.monotonic()
                    received = offset
                    with part.open('ab' if offset else 'wb') as stream:
                        for block in reply.iter_content(1024*1024):
                            if received+len(block) > item['size']:
                                raise ValueError('Server exceeded published file size')
                            stream.write(block); received += len(block)
                            if time.monotonic()-last > 20:
                                print(f'{name}: {received/1e9:.3f}/{item["size"]/1e9:.3f} GB; {(received-offset)/(time.monotonic()-started)/1e6:.1f} MB/s', flush=True)
                                last = time.monotonic()
                if received != item['size']:
                    raise requests.ConnectionError('Truncated response')
                break
            except requests.RequestException as exc:
                print(f'Retrying {name}: {type(exc).__name__}',flush=True)
                if attempt == 7:
                    raise
                time.sleep(min(2**attempt,30))
        if checksum(part) != item['checksum']:
            raise ValueError(f'Checksum mismatch: {name}; partial file preserved')
        part.rename(target)
        print(f'Verified {name}',flush=True)
    summary = {'dataset':'OpenForensics v1.0.0 subset', 'record':RECORD, 'budget_bytes':budget,
               'files':[{k:files[name][k] for k in ('key','size','checksum')} for name in selected],
               'stored_bytes':disk_bytes(root), 'complete_dataset':False}
    (root/'download-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('DOWNLOAD COMPLETE',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/research/openforensics'))
    parser.add_argument('--starter-only',action='store_true',help='Download training archive and annotations; fetch held-out members with prepare --remote')
    args=parser.parse_args()
    download(args.output,selected=FILES[:5] if args.starter_only else FILES)
