"""Freeze original-guided crop geometry; never run facial-forgery classifiers."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_fixed_crop import original_face_box


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs = ROOT / 'data/research/deepfaketimit/prepared-inputs/inputs.json'
    verification_path = ROOT / 'output/research/journal-open-holdout-v1-20261103/verification.json'
    verified = json.loads(verification_path.read_text())
    if not verified['verified'] or sha(inputs) != verified['input_manifest_sha256']:
        raise ValueError('Verified frame inputs changed')
    rules_path = ROOT / 'research/configs/journal_open_holdout_preparation_v1.json'
    rules = json.loads(rules_path.read_text())
    model_path = ROOT / 'models/face-features/yunet.onnx'
    if sha(model_path) != rules['detector_sha256']: raise ValueError('Face detector differs from preparation rule')
    rows = json.loads(inputs.read_text())
    output = ROOT / 'data/research/deepfaketimit/fixed-crops-v1'
    output.mkdir(parents=True, exist_ok=False)
    freeze = {'role': 'original-guided fixed crop preparation, not a final classifier evaluation freeze',
              'input_manifest_sha256': sha(inputs), 'verification_sha256': sha(verification_path),
              'rules': rules, 'rules_sha256': sha(rules_path), 'opencv': cv2.__version__, 'pillow': Image.__version__,
              'code_sha256': {p: sha(ROOT / p) for p in ('research/journal_fixed_crop.py', 'scripts/prepare_journal_fixed_crops.py')},
              'final_holdout_execution_enabled': False}
    (output / 'crop-preparation-freeze.json').write_text(json.dumps(freeze, indent=2), encoding='utf-8')
    cv2.setNumThreads(rules['opencv_threads'])
    net = cv2.FaceDetectorYN.create(str(model_path), '', (512, 384), rules['face_score_threshold'],
                                   rules['nms_threshold'], rules['top_k'])
    manifest = []; pair_errors = []
    for pair in rows:
        reason = None; detection = None; images = {}
        for label in ('real', 'fake'):
            if label + '_path' not in pair:
                reason = 'paired_frame_preparation_failed'; continue
            path = Path(pair[label + '_path'])
            if sha(path) != pair[label + '_sha256']: raise ValueError('Frame changed before cropping')
            with Image.open(path) as image: images[label] = image.convert('RGB')
        if not reason:
            if images['real'].size != images['fake'].size or pair['real_sequence_frames'] != pair['fake_sequence_frames']:
                reason = 'pair_frame_geometry_or_count_mismatch'
            else:
                width, height = images['real'].size
                net.setInputSize((width, height))
                _, proposals = net.detect(cv2.cvtColor(np.asarray(images['real']), cv2.COLOR_RGB2BGR))
                detection, reason = original_face_box(proposals, width, height,
                    rules['face_score_threshold'], rules['minimum_box_side_pixels'], rules['margin_each_side_fraction'])
        if reason: pair_errors.append({'original_subject': pair['original_subject'], 'utterance': pair['utterance'], 'error': reason})
        for label in ('real', 'fake'):
            key = f"DeepfakeTIMIT-HQ:{pair['original_subject']}:{pair['utterance']}:{label}"
            row = {'sample_id': hashlib.sha256(key.encode()).hexdigest(), 'label': label,
                   'domain': 'DeepfakeTIMIT-HQ-with-VidTIMIT-real', 'split': 'fresh_external',
                   'group_id': pair['group_id'], 'original_subject': pair['original_subject'],
                   'paired_subject': pair['paired_subject'], 'utterance': pair['utterance'],
                   'baseline_frame_sha256': pair.get(label + '_sha256'), 'baseline_frame_path': pair.get(label + '_path'),
                   'crop_box': detection['box'] if detection else None,
                   'crop_reference': 'matching real frame only', 'status': 'failed' if reason else 'prepared',
                   'error': reason, 'crop_path': None, 'crop_sha256': None}
            if not reason:
                path = output / (row['sample_id'] + '.png')
                images[label].crop(tuple(detection['box'])).save(path)
                row.update(crop_path=str(path), crop_sha256=sha(path),
                           original_face_detection_score=detection['original_face_detection_score'])
            manifest.append(row)
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    by_class = {label: {'eligible': sum(r['label'] == label for r in manifest),
                        'prepared': sum(r['label'] == label and r['status'] == 'prepared' for r in manifest),
                        'failed': sum(r['label'] == label and r['status'] == 'failed' for r in manifest)}
                for label in ('real', 'fake')}
    report = {'stage': 'fixed_crops_completed', 'eligible_frames': len(manifest), 'by_class': by_class,
              'connected_identity_groups': len({r['group_id'] for r in manifest}), 'pair_failures': pair_errors,
              'manifest_sha256': sha(manifest_path), 'preparation_freeze_sha256': sha(output / 'crop-preparation-freeze.json'),
              'deepfake_classifier_inference': False, 'degraded_face_redetection': False,
              'final_holdout_execution_enabled': False,
              'limitations': ['Uses matching original frames to fix geometry; not end-to-end upload preprocessing.',
                             'Only 16 connected subject pairs; class-specific preparation coverage is not detector accuracy.',
                             'Source annotation crops and external detector-assisted crops have different preparation histories.']}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
