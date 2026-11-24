"""Acquire the official ImageNet-1K ResNet18 checkpoint into the workspace."""
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.model import RESNET_WEIGHTS, resnet_weight_digest

URL = 'https://download.pytorch.org/models/resnet18-f37072fd.pth'

if __name__ == '__main__':
    RESNET_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not RESNET_WEIGHTS.exists():
        temporary = RESNET_WEIGHTS.with_suffix('.part')
        torch.hub.download_url_to_file(URL, str(temporary), hash_prefix='f37072fd')
        temporary.replace(RESNET_WEIGHTS)
    digest = resnet_weight_digest()
    metadata = dict(url=URL, weights='ResNet18_Weights.IMAGENET1K_V1', sha256=digest,
        verification='Official URL and published SHA256 filename prefix; full digest recorded locally',
        pretraining='ImageNet-1K; not a deepfake classifier', bytes=RESNET_WEIGHTS.stat().st_size)
    RESNET_WEIGHTS.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
