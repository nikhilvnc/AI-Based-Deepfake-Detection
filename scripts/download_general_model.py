"""Download only pinned public safetensors/config files, checking Hub SHA-256."""
import hashlib
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.general_detector import MODEL_ID, MODEL_DIR, REVISION


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    names = ['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md']
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        response = client.get(f'https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true')
        response.raise_for_status()
        metadata = {f['rfilename']: f for f in response.json()['siblings']}
        records = {}
        for name in names:
            info = metadata[name]
            expected = info.get('lfs', {}).get('sha256')
            target = MODEL_DIR / name
            if target.exists() and expected and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
                print(f'{name}: verified existing file', flush=True)
                records[name] = expected
                continue
            partial = target.with_suffix(target.suffix + '.part')
            digest, count = hashlib.sha256(), 0
            try:
                with client.stream('GET', f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}') as source:
                    source.raise_for_status()
                    with partial.open('wb') as output:
                        for chunk in source.iter_bytes(1024 * 1024):
                            count += len(chunk)
                            if count > 500 * 1024 * 1024:
                                raise RuntimeError('Model file exceeded 500 MB download cap')
                            output.write(chunk)
                            digest.update(chunk)
                if info.get('size') and count != info['size']:
                    raise RuntimeError(f'Size mismatch: {name}')
                if expected and digest.hexdigest() != expected:
                    raise RuntimeError(f'Checksum mismatch: {name}')
                partial.replace(target)
                records[name] = digest.hexdigest()
                print(f'{name}: {count:,} bytes verified', flush=True)
            finally:
                partial.unlink(missing_ok=True)
        (MODEL_DIR / 'provenance.json').write_text(json.dumps({'model_id': MODEL_ID, 'revision': REVISION, 'sha256': records}, indent=2))


if __name__ == '__main__':
    main()
