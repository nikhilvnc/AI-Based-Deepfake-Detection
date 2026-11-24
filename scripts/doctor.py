"""Offline readiness check. No inference, network calls, or uploads."""
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.detector import MODEL_DIR, MODEL_ID, REVISION
from backend.version import APP_VERSION
from backend.general_detector import general_detector
from backend.face_features import MODEL_PATH


def main():
    checks = []
    def check(name,passed,detail):
        checks.append({'check':name,'passed':bool(passed),'detail':detail})
        print(f"[{'OK' if passed else 'FAIL'}] {name}: {detail}")
    check('Python',sys.version_info[:2] == (3,12),sys.version.split()[0]+' (tested target: 3.12)')
    for name in ['fastapi','uvicorn','python-multipart','Pillow','numpy','opencv-python-headless','torch','transformers','safetensors','reportlab']:
        try:
            version = importlib.metadata.version(name)
            check(name,True,version)
        except importlib.metadata.PackageNotFoundError:
            check(name,False,'Missing; run setup')
    check('Frontend build',(ROOT/'frontend/dist/index.html').is_file(),'frontend/dist/index.html')
    check('Whole-image model', general_detector.ready(), 'models/general-siglip; setup: scripts/download_general_model.py')
    check('Face landmark model', MODEL_PATH.is_file(), 'models/face-features/yunet.onnx; setup: scripts/download_face_features.py')
    try:
        config = json.loads((MODEL_DIR/'config.json').read_text())
        processor = json.loads((MODEL_DIR/'preprocessor_config.json').read_text())
        check('Model labels',config.get('id2label') == {'0':'Real','1':'Fake'},'0=Real, 1=Fake required')
        check('Processor',processor.get('size') == {'height':224,'width':224} and processor.get('image_mean') == [.5,.5,.5] and processor.get('image_std') == [.5,.5,.5],'224 square; mean/std 0.5')
        from safetensors import safe_open
        with safe_open(MODEL_DIR/'model.safetensors',framework='numpy') as model:
            check('Checkpoint header',model.get_slice('classifier.weight').get_shape() == [2,768],'safetensors classifier shape [2,768]')
    except Exception as exc:
        check('Checkpoint',False,f'{type(exc).__name__}: {exc}')
    passed = all(c['passed'] for c in checks)
    print(f'VeriTrace {APP_VERSION} | {MODEL_ID} | revision {REVISION}')
    print('READY FOR LOCAL DEMO' if passed else 'SETUP REQUIRED')
    print('Readiness is not a detector accuracy or calibration check.')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
