"""Verify acquired paired frames and emit a new open-holdout sample-plan amendment."""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.deepfaketimit_data import hq_inventory


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = ROOT / 'data/research/deepfaketimit'
    folder = base / 'prepared-inputs'
    status = json.loads((folder / 'status.json').read_text())
    if status['stage'] != 'completed': raise ValueError('Acquisition is incomplete')
    plan = json.loads((folder / 'preparation-plan.json').read_text())
    for filename, digest in plan['code_sha256'].items():
        if sha(ROOT / filename) != digest: raise ValueError('Preparation code changed')
    acquisition = json.loads((base / 'acquisition.json').read_text())
    if sha(base / 'DeepfakeTIMIT.tar.gz') != acquisition['archive_sha256']:
        raise ValueError('Downloaded archive changed')
    expected = hq_inventory(acquisition['members'])
    rows = json.loads((folder / 'inputs.json').read_text())
    if len(rows) != len(expected) or len({r['fake_archive_member'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate input grid')
    expected_by_name = {r['fake_archive_member']: r for r in expected}
    hashes = set(); errors = []; differences = []
    for row in rows:
        if any(row[k] != v for k, v in expected_by_name[row['fake_archive_member']].items()):
            raise ValueError('Subject/utterance/group metadata changed')
        if row['status'] != 'frames_prepared':
            errors.append({'member': row['fake_archive_member'], 'error': row.get('error')})
        else:
            if row['fake_frame_index'] != row['fake_sequence_frames'] // 2: raise ValueError('Wrong fake frame index')
            if row['fake_sequence_frames'] != row['real_sequence_frames']:
                differences.append(row['fake_archive_member'])
        for label in ('real', 'fake'):
            if label + '_path' not in row: continue
            path = Path(row[label + '_path'])
            if sha(path) != row[label + '_sha256']: raise ValueError('Frame bytes changed')
            with Image.open(path) as image:
                image.load()
                if image.mode != 'RGB' or list(image.size) != row[label + '_dimensions']:
                    raise ValueError('Decode or image geometry mismatch')
            if row[label + '_sha256'] in hashes: raise ValueError('Exact duplicate prepared frame')
            hashes.add(row[label + '_sha256'])
    # Exact-byte screening only. Re-encoding, unknown cross-dataset identities,
    # and pretrained encoder overlap require separate disclosure/audit.
    import csv
    with (ROOT / 'data/research/journal-source-v1/manifest.csv').open(newline='', encoding='utf-8') as f:
        source = list(csv.DictReader(f))
    source_hashes = {r[k] for r in source for k in ('sha256', 'original_sha256') if r.get(k)}
    external_hashes = hashes | {r['real_original_sha256'] for r in rows} | {r['fake_video_sha256'] for r in rows}
    if source_hashes & external_hashes: raise ValueError('Exact source/external overlap')
    verified = {'verified': True, 'source_utterances': len(rows), 'real_frames': len(rows),
                'fake_frames': sum(r['status'] == 'frames_prepared' for r in rows),
                'subjects': len({r['original_subject'] for r in rows}), 'known_identity_groups': len({r['group_id'] for r in rows}),
                'preparation_failures': errors, 'real_fake_frame_count_mismatches': differences,
                'input_manifest_sha256': sha(folder / 'inputs.json'), 'preparation_plan_sha256': sha(folder / 'preparation-plan.json'),
                'exact_byte_overlap_with_audited_source': 0, 'near_duplicate_screen_complete': False,
                'cross_dataset_identity_independence_proven': False, 'real_archive_full_md5_checked': False,
                'real_download_integrity': 'exact HTTP ranges and per-member ZIP CRC32; local SHA256 fingerprints',
                'detector_inference': False, 'fixed_face_crops_complete': False, 'final_holdout_execution_enabled': False}
    output = ROOT / 'output/research/journal-open-holdout-v1-20261103'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'verification.json').write_text(json.dumps(verified, indent=2), encoding='utf-8')
    old_path = ROOT / 'output/research/journal-evaluation-plan-20261103/sample-plan.json'
    amended = json.loads(old_path.read_text())
    amended.update(status='open_data_sample_plan_amendment_not_final_freeze',
                   supersedes_candidate_only={'previous_plan': str(old_path), 'sha256': sha(old_path),
                       'reason': 'User requested a directly downloadable alternative to an approval-gated dataset.'})
    amended['primary_domains'] = ['OpenForensics-reused-source-test', 'DeepfakeTIMIT-HQ-with-VidTIMIT-real']
    amended['candidate_external'] = {'dataset': 'DeepfakeTIMIT higher_quality plus matched VidTIMIT',
        'real_frames': verified['real_frames'], 'fake_frames': verified['fake_frames'],
        'known_identity_groups': verified['known_identity_groups'], 'subjects': verified['subjects'],
        'access': 'author-released public downloads verified', 'media_acquired': True,
        'prepared_frame_manifest': str(folder / 'inputs.json'), 'prepared_frame_manifest_sha256': verified['input_manifest_sha256'],
        'verification_sha256': sha(output / 'verification.json'), 'fixed_crop_manifest_bound': False,
        'selection': 'all HQ source utterances; one numeric/decoded center frame each; no score-based exclusions',
        'limitations': ['Only 16 connected subject pairs; no 5-percentage-point precision promise.',
                       'Older generator and controlled recordings; not modern in-the-wild generalization.',
                       'Real JPEG frames and fake video encoding differ; decoding to PNG does not remove that confound.',
                       'Frame-level detector-only study; no temporal or audio evaluation.']}
    total_images = amended['source']['images'] + verified['real_frames'] + verified['fake_frames']
    amended['resource_planning']['projected_wall_seconds'] = total_images * amended['resource_planning']['pilot_wall_seconds_per_image_all_models_conditions']
    amended['resource_planning']['existing_dataset_bytes'] = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
    amended['resource_planning']['remaining_dataset_bytes'] = 15000000000 - amended['resource_planning']['existing_dataset_bytes']
    amended['remaining_before_freeze'] = ['Fixed-crop eligibility and class-specific face/crop failures',
        'Duplicate/overlap screening beyond exact bytes and provenance limitations',
        'Final inference runner, coverage and descriptive cross-domain contrasts',
        'Controlled CPU timing and final code/environment/protocol bindings']
    amended['amendment_code_sha256'] = sha(Path(__file__))
    (output / 'sample-plan.json').write_text(json.dumps(amended, indent=2), encoding='utf-8')
    print(json.dumps(verified, indent=2))


if __name__ == '__main__': main()
