import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

import scripts.prepare_journal_fixed_crops as pipeline


def test_pipeline_uses_original_only_and_retains_both_failed_members(tmp_path, monkeypatch):
    # Sandboxed Windows temp roots can exceed MAX_PATH with hashed filenames.
    if os.name == 'nt':
        tmp_path = Path('\\\\?\\' + str(tmp_path.resolve()))
    real_root = pipeline.ROOT
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    def write(path, value):
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value), encoding='utf-8')
        return p
    model = tmp_path / 'models/face-features/yunet.onnx'
    model.parent.mkdir(parents=True)
    model.write_bytes(b'test model; never loaded')
    rules = json.loads((real_root / 'research/configs/journal_open_holdout_preparation_v1.json').read_text())
    rules['detector_sha256'] = hashlib.sha256(model.read_bytes()).hexdigest()
    write('research/configs/journal_open_holdout_preparation_v1.json', rules)
    for name in ('research/journal_fixed_crop.py', 'scripts/prepare_journal_fixed_crops.py'):
        p = tmp_path / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('fixture')
    records = []
    for i in range(2):
        row = dict(original_subject=f'person{i}', paired_subject=f'donor{i}', utterance='sa1',
                   group_id=f'group{i}', real_sequence_frames=10, fake_sequence_frames=10)
        for label, value in [('real', 27), ('fake', 71)]:
            path = tmp_path / f'{i}-{label}.png'
            size = (64, 64) if i == 0 or label == 'real' else (65, 64)
            Image.new('RGB', size, (value, value, value)).save(path)
            row[label + '_path'] = str(path)
            row[label + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(row)
    inputs = write('data/research/deepfaketimit/prepared-inputs/inputs.json', records)
    write('output/research/journal-open-holdout-v1-20261103/verification.json',
          {'verified': True, 'input_manifest_sha256': hashlib.sha256(inputs.read_bytes()).hexdigest()})
    class Detector:
        calls = 0
        def setInputSize(self, size): assert size == (64, 64)
        def detect(self, image):
            self.calls += 1
            assert (image == 27).all(), 'Fake frame must never guide box selection'
            return None, np.array([[10, 10, 40, 40] + [0.] * 10 + [.95]])
    detector = Detector()
    monkeypatch.setattr(pipeline.cv2.FaceDetectorYN, 'create', lambda *args: detector)
    pipeline.main()
    output = tmp_path / 'data/research/deepfaketimit/fixed-crops-v1'
    manifest = json.loads((output / 'manifest.json').read_text())
    report = json.loads((output / 'report.json').read_text())
    assert detector.calls == 1
    assert len(manifest) == 4
    assert manifest[0]['crop_box'] == manifest[1]['crop_box'] == [2, 2, 58, 58]
    assert all(r['status'] == 'failed' and r['crop_path'] is None for r in manifest[2:])
    assert report['by_class'] == {c: {'eligible': 2, 'prepared': 1, 'failed': 1} for c in ('real', 'fake')}
    assert report['deepfake_classifier_inference'] is False
