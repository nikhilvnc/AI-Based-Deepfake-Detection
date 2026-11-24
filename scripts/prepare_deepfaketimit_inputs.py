"""Acquire matched center frames only; no detector, fitting or final-test inference."""
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.deepfaketimit_data import center_member, hq_inventory
from research.remote_zip import RemoteZip


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    base = ROOT / 'data/research/deepfaketimit'
    report = json.loads((base / 'acquisition.json').read_text())
    archive_path = base / 'DeepfakeTIMIT.tar.gz'
    if sha(archive_path) != report['archive_sha256']: raise ValueError('Fake archive changed')
    selected = hq_inventory(report['members'])
    metadata_path = ROOT / 'output/research/open-holdout-search-20261103/vidtimit-api.json'
    metadata = json.loads(metadata_path.read_text())
    files = {r['key']: r for r in metadata['files']}
    output = base / 'prepared-inputs'
    output.mkdir(parents=True, exist_ok=True)
    plan = {'role': 'pre-inference acquisition; fixed face crops still pending', 'selection': selected,
            'quality': 'higher_quality_only', 'real_frame_rule': 'numeric middle frame floor(n/2) per source utterance',
            'fake_frame_rule': 'decode zero-based frame floor(frame_count/2) per corresponding HQ video',
            'missing_frame_rule': 'explicit preparation failure; no substitute frame or subject',
            'archive_sha256': report['archive_sha256'], 'real_metadata_sha256': sha(metadata_path),
            'code_sha256': {p: sha(ROOT / p) for p in ('scripts/prepare_deepfaketimit_inputs.py', 'research/deepfaketimit_data.py', 'research/remote_zip.py')},
            'opencv': cv2.__version__, 'pillow': Image.__version__, 'final_holdout_execution_enabled': False}
    plan_path = output / 'preparation-plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan: raise ValueError('Preparation plan changed')
    else: atomic_json(plan_path, plan)
    result_path = output / 'inputs.json'
    records = json.loads(result_path.read_text()) if result_path.exists() else []
    completed = {r['fake_archive_member'] for r in records}
    expected = {r['fake_archive_member']: r for r in selected}
    if len(completed) != len(records) or not completed <= set(expected):
        raise ValueError('Duplicate or unexpected prepared sample')
    for row in records:
        if any(row[k] != value for k, value in expected[row['fake_archive_member']].items()):
            raise ValueError('Prepared sample metadata changed')
        for label in ('real', 'fake'):
            if label + '_path' in row and sha(Path(row[label + '_path'])) != row[label + '_sha256']:
                raise ValueError('Prepared frame changed')
    started = time.monotonic()
    with tarfile.open(archive_path, 'r:*') as archive:
        for subject in sorted({r['original_subject'] for r in selected}):
            pending = [r for r in selected if r['original_subject'] == subject and r['fake_archive_member'] not in completed]
            if not pending: continue
            if time.monotonic() - started > 1800: raise TimeoutError('Preparation cap; completed rows retained')
            used = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
            if used + 100_000_000 > 15_000_000_000: raise ValueError('Dataset cap')
            info = files[subject + '.zip']
            # One original archive at a time, following the publisher's request.
            url = f'https://zenodo.org/records/158963/files/{subject}.zip'
            original = RemoteZip(url, info['size'], base / 'original-range-cache' / subject)
            for sample in pending:
                row = dict(sample)
                stem = hashlib.sha256(sample['fake_archive_member'].encode()).hexdigest()
                row['real_archive_publisher_checksum'] = info['checksum']
                row['real_archive_full_checksum_verified'] = False
                entry, count = center_member(original.entries, subject, sample['utterance'])
                raw = original.read(entry)
                row.update(real_archive_member=entry.filename, real_sequence_frames=count,
                           real_member_crc32=entry.CRC, real_original_sha256=hashlib.sha256(raw).hexdigest())
                real_path = output / (stem + '-real.png')
                with Image.open(io.BytesIO(raw)) as image:
                    row['real_dimensions'] = list(image.size)
                    image.convert('RGB').save(real_path)
                member = archive.getmember(sample['fake_archive_member'])
                if member.size != sample['fake_video_bytes'] or member.size > 30_000_000:
                    raise ValueError('Unexpected fake member size')
                video_raw = archive.extractfile(member).read()
                video_path = output / (stem + '.avi')
                if not video_path.exists(): video_path.write_bytes(video_raw)
                if sha(video_path) != hashlib.sha256(video_raw).hexdigest(): raise ValueError('Cached video changed')
                capture = cv2.VideoCapture(str(video_path))
                try:
                    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    index = frames // 2
                    if frames <= 0: raise ValueError('Video frame count unavailable')
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok: raise ValueError('Center frame decode failed')
                    fake_path = output / (stem + '-fake.png')
                    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(fake_path)
                    row.update(fake_frame_index=index, fake_sequence_frames=frames,
                               fake_dimensions=[frame.shape[1], frame.shape[0]],
                               fake_path=str(fake_path), fake_sha256=sha(fake_path), status='frames_prepared')
                except ValueError as exc:
                    row.update(status='fake_frame_preparation_failed', error=str(exc))
                finally: capture.release()
                row.update(real_path=str(real_path), real_sha256=sha(real_path), fake_video_sha256=sha(video_path))
                records.append(row); completed.add(sample['fake_archive_member'])
                atomic_json(result_path, records)
            status = {'stage': 'preparing', 'completed_pairs': len(records), 'total_pairs': len(selected),
                      'known_identity_groups': len({r['group_id'] for r in selected}), 'detector_inference': False}
            atomic_json(output / 'status.json', status)
            print(json.dumps(status), flush=True)
    if len(records) != len(selected): raise ValueError('Incomplete preparation')
    status = {'stage': 'completed', 'source_utterances': len(records),
              'prepared_real_frames': len(records), 'prepared_fake_frames': sum(r['status'] == 'frames_prepared' for r in records),
              'known_identity_groups': len({r['group_id'] for r in selected}),
              'subjects': len({r['original_subject'] for r in selected}),
              'input_manifest_sha256': sha(result_path), 'elapsed_seconds_this_invocation': time.monotonic() - started,
              'fixed_face_crops_complete': False, 'detector_inference': False, 'final_holdout_execution_enabled': False}
    atomic_json(output / 'status.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__': main()
