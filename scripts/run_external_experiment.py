"""Resume external acquisition, extraction and strictly frozen-policy evaluation."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.protocol import fingerprint

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'output/research/swappir-external-20261101'


def run():
    protocol = json.loads((RUN / 'protocol.json').read_text())
    def check_frozen():
        for name, expected in protocol['frozen_files'].items():
            if fingerprint(ROOT / name) != expected:
                raise ValueError(f'Frozen input changed: {name}')
    check_frozen()
    lock = RUN / 'run.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    def status(stage, state, **extra):
        temporary = RUN / 'status.tmp'
        temporary.write_text(json.dumps(dict(stage=stage, state=state, pid=os.getpid(),
            updated_utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2))
        temporary.replace(RUN / 'status.json')
    stage = 'starting'
    try:
        commands = [
            ('acquisition', ['scripts/prepare_swappir.py']),
            ('extraction', ['scripts/extract_research.py', 'data/research/swappir/manifest.csv',
                '--checkpoint', protocol['checkpoint'], '--output', str(RUN / 'features.json'), '--resume']),
            ('evaluation', ['scripts/evaluate_external.py', str(RUN / 'features.json'),
                '--fitted', protocol['fitted'], '--source-features', protocol['source_features'],
                '--output', str(RUN / 'results.json')]),
        ]
        with (RUN / 'execution.log').open('a', encoding='utf-8') as log:
            for stage, command in commands:
                check_frozen()
                status(stage, 'running')
                log.write(f'\nStarting {stage}\n'); log.flush()
                subprocess.run([sys.executable, '-u', *command], cwd=ROOT, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        status('complete', 'complete')
    except BaseException as error:
        status(stage, 'failed', error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    run()
