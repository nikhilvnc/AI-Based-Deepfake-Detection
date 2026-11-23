"""Metadata-only selection for the independently sourced DeepfakeTIMIT release."""
import hashlib
import re
from pathlib import PurePosixPath


def hq_inventory(members):
    rows = []; parent = {}; seen = set()
    def root(value):
        parent.setdefault(value, value)
        if parent[value] != value: parent[value] = root(parent[value])
        return parent[value]
    for member in members:
        name = member['name']
        if not name.endswith('.avi'): continue
        parts = PurePosixPath(name).parts
        if len(parts) != 4 or parts[0] != 'DeepfakeTIMIT' or parts[1] not in ('higher_quality', 'lower_quality'):
            raise ValueError('Unexpected video member layout')
        matched = re.fullmatch(r'([a-z]+\d+)-video-([fm][a-z0-9]{4})\.avi', parts[3])
        if not matched or not re.fullmatch(r'[fm][a-z0-9]{4}', parts[2]):
            raise ValueError('Unrecognized subject/utterance name')
        utterance, other = matched.groups(); subject = parts[2]
        if subject == other: raise ValueError('Self-pair is not a face swap')
        parent[root(subject)] = root(other)
        if parts[1] == 'higher_quality':
            key = (subject, utterance)
            if key in seen: raise ValueError('Duplicate HQ source utterance')
            seen.add(key)
            rows.append({'original_subject': subject, 'paired_subject': other, 'utterance': utterance,
                         'fake_archive_member': name, 'fake_video_bytes': member['size']})
    if not rows: raise ValueError('No HQ videos')
    groups = {}
    for person in parent: groups.setdefault(root(person), []).append(person)
    group_ids = {person: 'deepfaketimit:' + '-'.join(sorted(members))
                 for members in groups.values() for person in members}
    for row in rows: row['group_id'] = group_ids[row['original_subject']]
    return sorted(rows, key=lambda r: (r['original_subject'], r['utterance']))


def center_member(entries, subject, utterance):
    candidates = []
    for entry in entries:
        parts = PurePosixPath(entry.filename).parts
        if len(parts) >= 3 and subject in parts and utterance == parts[-2]:
            stem = PurePosixPath(parts[-1]).stem
            if stem.isdigit(): candidates.append((int(stem), entry))
    if not candidates: raise ValueError(f'Original frame sequence missing: {subject}/{utterance}')
    candidates.sort(key=lambda pair: pair[0])
    if len({n for n, _ in candidates}) != len(candidates): raise ValueError('Duplicate frame numbers')
    return candidates[len(candidates) // 2][1], len(candidates)
