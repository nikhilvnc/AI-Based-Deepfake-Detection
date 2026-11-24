"""Run a fixed research protocol through training, extraction and reporting."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(run_dir):
    run_dir = run_dir.resolve()
    protocol = json.loads((run_dir / 'protocol.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / protocol['checkpoint']
    manifest = ROOT / protocol['manifest']
    import hashlib
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != protocol['manifest_sha256']:
        raise ValueError('Protocol manifest fingerprint differs')
    def check_inputs():
        for name, digest in protocol.get('frozen_files', {}).items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen experiment input changed: {name}')
    check_inputs()
    lock = run_dir / 'run.lock'
    # Exclusive creation prevents two workers from mutating the same experiment.
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))

    def status(stage, state, **extra):
        path = run_dir / 'status.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps({'stage': stage, 'state': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}, indent=2), encoding='utf-8')
        temp.replace(path)

    stage = 'starting'
    try:
        train = ['scripts/train_research.py', str(manifest), '--output', str(checkpoint),
            '--backbone', protocol['backbone'], '--epochs', str(protocol['epochs']),
            '--batch-size', str(protocol['batch_size']), '--lr', str(protocol['lr']),
            '--seed', str(protocol['seed']), '--threads', str(protocol['threads'])]
        if protocol['augmentation']:
            train.append('--augment')
        if checkpoint.exists():
            train.append('--resume')
        stages = [
            ('training', train),
            ('extraction', ['scripts/extract_research.py', str(manifest), '--checkpoint', str(checkpoint),
                '--output', str(run_dir / 'features.json'), '--resume']),
            ('evaluation', ['scripts/evaluate_research.py', str(run_dir / 'features.json'),
                '--output', str(run_dir / 'results.json')]),
            ('reporting', ['scripts/summarize_research.py', str(run_dir), '--checkpoint', str(checkpoint)]),
        ]
        with (run_dir / 'execution.log').open('a', encoding='utf-8') as log:
            for stage, command in stages:
                check_inputs()
                status(stage, 'running')
                log.write(f'\nStarting {stage}: {datetime.now(timezone.utc).isoformat()}\n')
                log.flush()
                subprocess.run([sys.executable, '-u', *command], cwd=ROOT, stdout=log,
                    stderr=subprocess.STDOUT, check=True)
        status('complete', 'complete')
    except BaseException as error:
        status(stage, 'failed', error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    run(parser.parse_args().run_dir)
