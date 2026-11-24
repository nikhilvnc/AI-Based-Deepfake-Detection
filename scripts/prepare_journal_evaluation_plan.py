"""Bind a prospective evaluation sample plan; does not freeze or run inference."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    source = ROOT / 'data/research/journal-source-v1/manifest.csv'
    freeze_path = ROOT / 'output/research/journal-source-v1-20261103/development-freeze.json'
    freeze = json.loads(freeze_path.read_text())
    if sha(source) != freeze['manifest_sha256']: raise ValueError('Source manifest changed')
    with source.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = [r for r in reader if r['split'] == 'test']
    count, salt = 512, 'journal-source-evaluation-v1:'
    groups = sorted({r['group_id'] for r in rows},
                    key=lambda g: hashlib.sha256((salt + g).encode()).hexdigest())
    if len(groups) < count: raise ValueError('Insufficient source groups')
    selected_groups = set(groups[:count])
    selected = sorted([r for r in rows if r['group_id'] in selected_groups], key=lambda r: r['sha256'])
    if {r['label'] for r in selected} != {'real', 'fake'}: raise ValueError('Missing class')
    audit_path = ROOT / 'output/research/journal-holdout-inventory-20261103/audit.json'
    audit = json.loads(audit_path.read_text())
    test_groups = [r for r in audit['components'] if 'test' in r['splits']]
    pilot_status = json.loads((ROOT / 'output/research/journal-development-matrix-20261103/status.json').read_text())
    nominal_external_images = audit['inventory']['test']['original_sequences'] * 2
    dataset_bytes = sum(p.stat().st_size for p in (ROOT / 'data/research').rglob('*') if p.is_file())
    output = ROOT / 'output/research/journal-evaluation-plan-20261103'
    output.mkdir(parents=True, exist_ok=False)
    selected_path = output / 'reused-source-selection.csv'
    with selected_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(selected)
    plan = {
        'status': 'prospective_sample_plan_not_final_freeze',
        'primary_domains': ['OpenForensics-reused-source-test', 'FaceForensics++-Deepfakes-c23-candidate'],
        'primary_family_size': 12,
        'inspected_external_domains': 'Swappir/Roop/HiDF remain separate exploratory evidence',
        'source': {'manifest_sha256': sha(source), 'selected_manifest_sha256': sha(selected_path),
                   'selection': 'SHA256 salt plus known group ID; first 512; retain all group members',
                   'selection_salt': salt, 'groups': count, 'images': len(selected),
                   'class_counts': {c: sum(r['label'] == c for r in selected) for c in ('real', 'fake')},
                   'role': 'previously inspected source evaluation; not fresh confirmation',
                   'blank_identity_rows': sum(not r['identity_id'].strip() for r in selected)},
        'candidate_external': {'dataset': 'FaceForensics++', 'method': 'Deepfakes', 'quality': 'c23',
                               'split': 'official public test', 'nominal_images': nominal_external_images,
                               'frame_selection': 'one center frame per original/manipulated sequence; exact decoder/crop specification pending',
                               'all_official_test_sequences': True, 'known_components': len(test_groups),
                               'shared_official_split_components': sum(len(r['splits']) > 1 for r in test_groups),
                               'metadata_audit_sha256': sha(audit_path), 'access_verified': False,
                               'media_acquired': False, 'manifest_bound': False},
        'resource_planning': {'existing_dataset_bytes': dataset_bytes, 'dataset_cap_bytes': 15000000000,
                             'remaining_dataset_bytes': 15000000000 - dataset_bytes,
                             'final_inference_cap_seconds': 7200,
                             'pilot_wall_seconds_per_image_all_models_conditions': pilot_status['elapsed_seconds'] / pilot_status['samples'],
                             'projected_wall_seconds': (len(selected) + nominal_external_images) * pilot_status['elapsed_seconds'] / pilot_status['samples'],
                             'projection_is_controlled_latency': False},
        'precision_report_sha256': sha(ROOT / 'output/research/journal-precision-20261103/precision.json'),
        'selected_registry_sha256': sha(ROOT / 'output/research/journal-source-v1-20261103/selected-models.json'),
        'code_sha256': sha(Path(__file__)),
        'remaining_before_freeze': ['Authorized dataset access and actual download-byte inventory',
                                    'Decoder, center-frame and fixed-crop eligibility/failure rules',
                                    'Global source/donor/target grouping and duplicate/overlap audit',
                                    'Executable final runner, coverage and cross-domain contrasts',
                                    'Hardware-controlled timing and complete final code/environment binding'],
        'final_holdout_execution_enabled': False}
    (output / 'sample-plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps(plan, indent=2))


if __name__ == '__main__': prepare()
