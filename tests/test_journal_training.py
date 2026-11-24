import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from research.journal_training import (
    extract_features, fit_candidates, fit_linear_head, head_logits,
    normalized_pixels, source_fitting_rows, validate_cache,
)
from scripts.prepare_journal_source import quarantine


def fixture_rows(tmp_path):
    rows = []
    for i, split in enumerate(['train', 'train', 'dev', 'dev', 'calibration', 'calibration']):
        path = tmp_path/f'{i}.png'
        Image.new('RGB', (31, 45), (i*30, 90, 170)).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(dict(path=str(path), resolved_path=path, sha256=digest, split=split,
                         label='fake' if i % 2 else 'real', source_id=f's{i}', identity_id='',
                         group_id=f'g{i}', dataset='fixture'))
    return rows


class MeanEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.calls = 0
    def forward(self, x):
        self.calls += 1
        return x.mean((2, 3))


def test_normalization_uses_protocol_geometry_and_imagenet_values():
    result = normalized_pixels(Image.new('RGB', (100, 70), 'white'))
    assert result.shape == (3, 224, 224)
    assert result[:, 0, 0].tolist() == pytest.approx([(1-.485)/.229, (1-.456)/.224, (1-.406)/.225])


def test_quarantine_removes_whole_connected_family():
    rows = [dict(source_id='a', identity_id='x'), dict(source_id='b', identity_id='x|y'),
            dict(source_id='c', identity_id='y'), dict(source_id='d', identity_id='')]
    kept, removed = quarantine(rows, {'a'})
    assert kept == [rows[3]] and removed == rows[:3]


def test_source_fitting_never_reads_test_features(tmp_path):
    rows = fixture_rows(tmp_path)
    test = dict(rows[0], split='test', resolved_path=tmp_path/'nonexistent-test.png')
    assert source_fitting_rows(rows + [test]) == rows
    with pytest.raises(ValueError, match='source-fitting'):
        extract_features(MeanEncoder(), rows + [test], tmp_path/'cache.pt', {}, 3)


def test_extraction_resume_and_changed_binding_are_rejected(tmp_path):
    rows = fixture_rows(tmp_path); encoder = MeanEncoder(); path = tmp_path/'features.pt'
    def interrupt(value): raise RuntimeError('simulated interruption after partial save')
    with pytest.raises(RuntimeError):
        extract_features(encoder, rows, path, {'run': 'A'}, 3, progress=interrupt)
    assert not path.exists() and path.with_suffix('.partial.pt').exists()
    calls = encoder.calls
    cache = extract_features(encoder, rows, path, {'run': 'A'}, 3)
    assert encoder.calls == calls and cache['features'].shape == (6, 3)
    assert torch.equal(cache['features'], extract_features(encoder, rows, path, {'run':'A'}, 3)['features'])
    with pytest.raises(ValueError, match='binding'):
        extract_features(encoder, rows, path, {'run':'B'}, 3)
    with pytest.raises(ValueError, match='order'):
        validate_cache(cache, {'run':'A'}, list(reversed(rows)), 3)


def test_extraction_detects_changed_asset_and_budget(tmp_path):
    rows = fixture_rows(tmp_path)
    with pytest.raises(TimeoutError):
        extract_features(MeanEncoder(), rows, tmp_path/'budget.pt', {}, 3, budget_seconds=0)
    Path(rows[0]['resolved_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        extract_features(MeanEncoder(), rows, tmp_path/'altered.pt', {}, 3)


def test_head_fit_is_reproducible_and_learns_simple_classification():
    torch.set_num_threads(2)
    x = torch.tensor([[-2., 1.], [-1., .5], [1., .5], [2., 1.]])
    a, losses = fit_linear_head(x, [0, 0, 1, 1], 42, .03, epochs=60, batch_size=4)
    b, _ = fit_linear_head(x, [0, 0, 1, 1], 42, .03, epochs=60, batch_size=4)
    assert all(torch.equal(a.state_dict()[k], v) for k, v in b.state_dict().items())
    assert losses[-1] < losses[0]
    assert np.array(head_logits(a, x))[:2].max() < np.array(head_logits(a, x))[2:].min()


def test_calibration_cannot_change_learning_rate_selection_or_heads(tmp_path):
    rows = fixture_rows(tmp_path)
    x = torch.tensor([[-2., 1.], [2., 1.], [-1., .5], [1., .5], [-3., 0.], [3., 0.]])
    cache = {'features': x, 'sample_ids': [r['sha256'] for r in rows], 'binding': {'run':'fixture'}}
    config = dict(seeds=[17,42,73], learning_rates=[.01,.03], head_epochs=5, head_batch_size=2, weight_decay=.01)
    one = fit_candidates(cache, rows, config, tmp_path/'one')
    changed = copy.deepcopy(rows)
    for row in changed:
        if row['split'] == 'calibration': row['label'] = 'real' if row['label'] == 'fake' else 'fake'
    two = fit_candidates(cache, changed, config, tmp_path/'two')
    assert one['selected_learning_rate'] == two['selected_learning_rate']
    assert one['candidate_mean_development_auroc'] == two['candidate_mean_development_auroc']
    assert len(one['selected']) == 3
    for candidate in one['candidates']:
        a = torch.load(tmp_path/'one'/candidate['checkpoint'], weights_only=True)
        b = torch.load(tmp_path/'two'/candidate['checkpoint'], weights_only=True)
        assert all(torch.equal(a['state_dict'][k], v) for k, v in b['state_dict'].items())
    changed_config = dict(config, head_epochs=6)
    with pytest.raises(ValueError, match='binding'):
        fit_candidates(cache, rows, changed_config, tmp_path/'one')


def test_fitting_requires_exact_sample_binding(tmp_path):
    rows = fixture_rows(tmp_path)
    cache = {'features': torch.zeros(6, 2), 'sample_ids': ['wrong']*6, 'binding': {}}
    with pytest.raises(ValueError, match='Features and rows'):
        fit_candidates(cache, rows, {}, tmp_path/'heads')


def test_source_worker_exports_selected_registry_and_rejects_changed_freeze(tmp_path, monkeypatch):
    from scripts import run_journal_source as worker
    rows = fixture_rows(tmp_path)
    config = {'latency': {'intraop_threads': 2, 'interop_threads': 1},
              'budgets': {'new_model_cache_bytes': 2_000_000_000, 'feature_extraction_seconds': 60},
              'training': {'seeds': [17,42,73], 'learning_rates': [.01,.03],
                           'head_epochs': 2, 'head_batch_size': 2, 'weight_decay': .01}}
    config_path = tmp_path/'config.json'; config_path.write_text(json.dumps(config))
    weight_dir = tmp_path/'models/imagenet'; weight_dir.mkdir(parents=True)
    (weight_dir/worker.MODEL_FILES['vit_b16_linear']).write_bytes(b'fixture only')
    binding = {'weights': {'resnet18_linear': {'sha256':'fixture'}, 'vit_b16_linear': {'sha256':'fixture'}},
               'test_fixture': True}
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'CONFIG', config_path)
    monkeypatch.setattr(worker, 'WIDTHS', {'resnet18_linear': 3, 'vit_b16_linear': 3})
    monkeypatch.setattr(worker, 'build_binding', lambda *_: (copy.deepcopy(binding), rows))
    monkeypatch.setattr(worker, 'load_encoder', lambda *_: MeanEncoder())
    monkeypatch.setattr(worker.torch, 'set_num_interop_threads', lambda _: None)
    run = tmp_path/'run'
    worker.run_source('unused-manifest', 'unused-audit', run, execute=True)
    status = json.loads((run/'status.json').read_text())
    registry = json.loads((run/'selected-models.json').read_text())
    assert status['stage'] == 'source_fitting_completed' and status['complete']
    assert len(registry['models']) == 2
    assert all(len(value) == 3 for value in registry['models'].values())
    assert not registry['final_holdout_execution_enabled']
    assert (run/'report.md').is_file() and not (run/'run.lock').exists()
    binding['test_fixture'] = 'changed'
    with pytest.raises(ValueError, match='inputs/code/environment differ'):
        worker.run_source('unused-manifest', 'unused-audit', run, execute=True)
    assert not (run/'run.lock').exists()
