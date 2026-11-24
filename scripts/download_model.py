"""Explicit one-time download; images are never sent to the model host."""
import sys
import json
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_hub import snapshot_download
from backend.detector import MODEL_DIR, MODEL_ID, REVISION

if __name__ == "__main__":
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=MODEL_DIR,
                      allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors", "README.md"])
    manifest_path = Path(__file__).resolve().parents[1]/'docs/model-checksums.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['model_id'] != MODEL_ID or manifest['revision'] != REVISION:
            raise RuntimeError('Model checksum manifest does not match the selected checkpoint revision.')
        for name, expected in manifest['sha256'].items():
            digest = hashlib.sha256()
            with (MODEL_DIR/name).open('rb') as handle:
                for chunk in iter(lambda:handle.read(1024*1024),b''): digest.update(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(f'Checkpoint integrity check failed for {name}. Re-download the pinned model.')
        print('Pinned checkpoint SHA-256 checks passed.')
    print(f"Baseline downloaded to {MODEL_DIR}")
