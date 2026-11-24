"""Acquire the specified general-purpose ImageNet ViT, never a deepfake checkpoint."""
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://download.pytorch.org/models/vit_b_16-c867db91.pth'
WEIGHT = ROOT / 'models/imagenet/vit_b_16-c867db91.pth'


def main():
    WEIGHT.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHT.exists():
        part = WEIGHT.with_suffix('.part')
        torch.hub.download_url_to_file(URL, str(part), hash_prefix='c867db91', progress=False)
        part.replace(WEIGHT)
    digest = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    if not digest.startswith('c867db91'):
        raise ValueError('Official filename SHA-256 prefix mismatch')
    record = dict(url=URL, weights='ViT_B_16_Weights.IMAGENET1K_V1', sha256=digest,
                  bytes=WEIGHT.stat().st_size, pretraining='ImageNet-1K; general-purpose classification',
                  verification='Official HTTPS download and published filename hash prefix; full hash recorded locally')
    WEIGHT.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
