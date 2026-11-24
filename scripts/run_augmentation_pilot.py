"""Budget-enforced sequential pilot worker; preserves previous completed epochs on timeout."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import fingerprint,load_manifest,asset_fingerprint

ROOT=Path(__file__).resolve().parents[1]


def used_bytes(path):
    total=0
    for entry in path.rglob('*'):
        try:
            if entry.is_file():total+=entry.stat().st_size
        except FileNotFoundError:
            pass  # An atomic checkpoint replacement can remove a temporary file.
    return total


def run(run_dir):
    run_dir=run_dir.resolve();p=json.loads((run_dir/'protocol.json').read_text())
    def verify():
        for name,digest in p['code_fingerprints'].items():
            if fingerprint(ROOT/name)!=digest:raise ValueError(f'Frozen code changed: {name}')
        if fingerprint(ROOT/p['initial_weights'])!=p['initial_sha256']:raise ValueError('Initial weights changed')
        if fingerprint(ROOT/p['manifest'])!=p['manifest_sha256']:raise ValueError('Manifest changed')
        if asset_fingerprint(load_manifest(ROOT/p['manifest']))!=p['assets_sha256']:raise ValueError('Asset content changed')
    lock=run_dir/'run.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    child=None;stage='verification'
    def status(state,**extra):
        tmp=run_dir/'status.tmp';tmp.write_text(json.dumps(dict(state=state,stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2));tmp.replace(run_dir/'status.json')
    try:
        budget=run_dir/'budget.json'
        if budget.exists():started=json.loads(budget.read_text())['started_unix']
        else:
            started=time.time();budget.write_text(json.dumps({'started_unix':started,'limit_seconds':p['budget_seconds'],'note':'Deadline persists across restarts'}))
        def within_budget():
            if time.time()-started>=p['budget_seconds']:raise TimeoutError('90-minute budget exhausted; last completed epoch/features preserved')
            # Reserve enough space for one atomic checkpoint write plus small features.
            if used_bytes(run_dir)+180_000_000>p['budget_bytes']:raise RuntimeError('Output storage reserve would exceed approved 1 GB')
        within_budget()
        commands=[]
        for a in ('A','B'):commands.append((f'train_{a}',['scripts/train_augmentation_pilot.py',str(run_dir),a]))
        for a in ('A','B'):commands.append((f'extract_{a}',['scripts/extract_research.py',str(ROOT/p['manifest']),
            '--checkpoint',str(run_dir/a/'checkpoint.pt'),'--output',str(run_dir/a/'features.json'),'--resume','--raw-logits']))
        commands.append(('evaluate',['scripts/evaluate_augmentation_pilot.py',str(run_dir)]))
        with (run_dir/'execution.log').open('a',encoding='utf-8') as log:
            for stage,command in commands:
                within_budget();verify();within_budget();status('running',elapsed_seconds=time.time()-started)
                log.write(f'\nStarting {stage} at {datetime.now(timezone.utc).isoformat()}\n');log.flush()
                child=subprocess.Popen([sys.executable,'-u',*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    within_budget();status('running',child_pid=child.pid,elapsed_seconds=time.time()-started,output_bytes=used_bytes(run_dir))
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
                if child.returncode:raise RuntimeError(f'{stage} exited {child.returncode}')
                child=None
        stage='complete';status('complete',elapsed_seconds=time.time()-started,output_bytes=used_bytes(run_dir))
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        status('budget_exhausted' if isinstance(error,TimeoutError) else 'failed',error=str(error))
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir',type=Path);run(parser.parse_args().run_dir)
