"""Audit all known RTFS donor/target links before selecting any media."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'output/research/open-holdout-search-20261103'


def main():
    def read(name):
        with (FOLDER / ('rtfs-' + name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    videos = {r['filename']: r['id'] for r in read('videos')}
    api = json.loads((FOLDER / 'rtfs-api.json').read_text())
    outcomes = []
    for methods in [('uniface',), ('inswapper', 'uniface')]:
        parent = {}
        def root(x):
            parent.setdefault(x, x)
            if parent[x] != x: parent[x] = root(parent[x])
            return parent[x]
        rows = [r for method in methods for r in read(method) if r['success'] == 'True']
        for row in rows:
            parent[root('video:' + videos[row['video']])] = root('photo:' + row['photo'])
        counts = Counter(root('video:' + videos[r['video']]) for r in rows)
        outcomes.append({'methods': methods, 'generated_files': len(rows), 'known_connected_groups': len(counts),
                         'group_generated_file_counts': sorted(counts.values(), reverse=True)})
    result = {'repository': api['id'], 'revision': api['sha'], 'gated': api['gated'],
              'declared_license': api['cardData']['license'], 'reported_storage_bytes': api['usedStorage'],
              'metadata_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(FOLDER.glob('rtfs-*')) if p.is_file()},
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'analyses': outcomes, 'decision': 'Not selected for main connected-group uncertainty study',
              'reason': 'Known reused donor/photo and original-video links collapse the full two-generator graph to one component; do not split connected groups to inflate precision.',
              'media_downloaded': False, 'detector_inference': False}
    with (FOLDER / 'rtfs-audit.json').open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)
    print(json.dumps({'analyses': outcomes, 'decision': result['decision']}, indent=2))


if __name__ == '__main__': main()
