import hashlib
import json
import subprocess

import pytest

from scripts import run_research_experiment as runner


def fixture_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('fixture')
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    protocol = dict(manifest='manifest.csv', checkpoint='checkpoint.pt', backbone='vit_adapter',
        epochs=10, batch_size=8, lr=.0001, seed=42, threads=4, augmentation=True,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (run_dir / 'protocol.json').write_text(json.dumps(protocol))
    return run_dir


def test_pipeline_order_and_checkpoint_resume(tmp_path, monkeypatch):
    run_dir = fixture_protocol(tmp_path, monkeypatch)
    (tmp_path / 'checkpoint.pt').write_bytes(b'existing')
    calls = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda command, **kwargs: calls.append(command))
    runner.run(run_dir)
    assert [call[2] for call in calls] == ['scripts/train_research.py', 'scripts/extract_research.py',
        'scripts/evaluate_research.py', 'scripts/summarize_research.py']
    assert '--resume' in calls[0] and '--resume' in calls[1]
    assert json.loads((run_dir / 'status.json').read_text())['state'] == 'complete'
    assert not (run_dir / 'run.lock').exists()


def test_failed_training_stops_before_evaluation(tmp_path, monkeypatch):
    run_dir = fixture_protocol(tmp_path, monkeypatch)
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(runner.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run(run_dir)
    assert len(calls) == 1
    state = json.loads((run_dir / 'status.json').read_text())
    assert state['stage'] == 'training' and state['state'] == 'failed'
    assert not (run_dir / 'run.lock').exists()


def test_duplicate_worker_and_changed_manifest_rejected(tmp_path, monkeypatch):
    run_dir = fixture_protocol(tmp_path, monkeypatch)
    lock = run_dir / 'run.lock'
    lock.write_text('existing worker')
    with pytest.raises(FileExistsError):
        runner.run(run_dir)
    assert lock.read_text() == 'existing worker'
    (tmp_path / 'manifest.csv').write_text('changed')
    with pytest.raises(ValueError, match='fingerprint'):
        runner.run(run_dir)


def test_changed_pretrained_weights_rejected_before_training(tmp_path, monkeypatch):
    run_dir = fixture_protocol(tmp_path, monkeypatch)
    path = run_dir/'protocol.json'
    protocol = json.loads(path.read_text())
    protocol['frozen_files'] = {'weights.pt': hashlib.sha256(b'original').hexdigest()}
    path.write_text(json.dumps(protocol))
    (tmp_path/'weights.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Frozen experiment input changed'):
        runner.run(run_dir)
    assert not (run_dir/'run.lock').exists()
