"""Fail closed on missing or altered production checkpoints; no network access."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def verify_models():
    manifests={
        'baseline-vit':json.loads((ROOT/'docs/model-checksums.json').read_text())['sha256'],
        'general-siglip':{
            'config.json':'4ae0303aff5c84eaeabc3721ccc931a8b2968ed8e1d1a1285159242bf2a36da0',
            'preprocessor_config.json':'0540e59bcd8f44c3d097169b846c4745186805fce5a876036f3f8c6d9edfcc32',
            'model.safetensors':'ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f'},
        'face-features':{'yunet.onnx':'8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'}}
    for folder,files in manifests.items():
        for name,expected in files.items():
            path=ROOT/'models'/folder/name
            with path.open('rb') as handle: actual=hashlib.file_digest(handle,'sha256').hexdigest()
            if actual!=expected: raise RuntimeError(f'Model integrity check failed: {folder}/{name}')
    return True
