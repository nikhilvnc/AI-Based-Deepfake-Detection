"""Paired descriptive comparison on an already inspected external subset."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.protocol import independent_groups
from research.statistics import cluster_interval

ROOT = Path(__file__).resolve().parents[1] / 'output/research'


def paired_comparison(first, second):
    a = {r['sha256']: r for r in first['findings']}
    b = {r['sha256']: r for r in second['findings']}
    if len(a) != len(first['findings']) or len(b) != len(second['findings']) or set(a) != set(b):
        raise ValueError('Comparison requires exactly the same unique test images')
    rows = [a[k] for k in sorted(a)]
    other = [b[k] for k in sorted(a)]
    for left, right in zip(rows, other):
        if any(left[k] != right[k] for k in ('label', 'source_id', 'identity_id', 'split')) or left['split'] != 'test':
            raise ValueError('Test metadata differs')
    y = np.array([r['label']=='fake' for r in rows])
    scores = [np.array([r['score'] for r in part], float) for part in (rows, other)]
    if any(not np.isfinite(s).all() or ((s < 0) | (s > 1)).any() for s in scores):
        raise ValueError('Invalid prediction score')
    correct_a, correct_b = [(s >= .5)==y for s in scores]
    delta = correct_b.astype(float)-correct_a.astype(float)
    groups = independent_groups(rows)
    return {'samples': len(rows), 'groups': len(set(groups)), 'raw_threshold': .5,
        'first_accuracy': float(correct_a.mean()), 'second_accuracy': float(correct_b.mean()),
        'accuracy_difference_second_minus_first': float(delta.mean()),
        'paired_group_bootstrap_95ci': cluster_interval(delta, groups),
        'first_wrong_second_correct': int((~correct_a & correct_b).sum()),
        'first_correct_second_wrong': int((correct_a & ~correct_b).sum()),
        'note': 'Exploratory post-test comparison; 500 connected source/identity bootstrap draws, seed 42. Not an untouched validation.'}


if __name__ == '__main__':
    first_dir = ROOT/'swappir-external-20261101'
    second_dir = ROOT/'resnet18-swappir-20261101'
    result = paired_comparison(*(json.loads((p/'features.json').read_text()) for p in (first_dir, second_dir)))
    result.update(first='deepfake-pretrained ViT adapter', second='ImageNet-pretrained ResNet18')
    (second_dir/'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
