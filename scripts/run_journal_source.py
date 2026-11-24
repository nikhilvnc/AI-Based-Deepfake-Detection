"""Bind, check and run only the journal source-fitting stage; no test inference."""
import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_evaluation import processing_environment
from research.journal_training import (
    MODEL_FILES, WIDTHS, atomic_json, digest_json, load_encoder, source_fitting_rows,
    normalized_pixels, extract_features, fit_candidates,
)
from research.protocol import load_manifest, fingerprint, asset_fingerprint
from PIL import Image

CONFIG = ROOT/'research/configs/journal_protocol_v1.json'
CODE_FILES = ['research/journal_training.py', 'research/journal_evaluation.py', 'research/protocol.py',
              'scripts/prepare_journal_source.py', 'scripts/run_journal_source.py']


def build_binding(manifest, audit_path, config):
    audit = json.loads(Path(audit_path).read_text(encoding='utf-8'))
    if fingerprint(manifest) != audit['manifest_sha256']:
        raise ValueError('Prepared source manifest differs from its audit')
    rows = load_manifest(manifest)
    if asset_fingerprint(rows) != audit['assets_sha256']:
        raise ValueError('Source assets differ from their audit')
    fitting = source_fitting_rows(rows)
    weights = {}
    for spec in config['main_models']:
        model_id = spec['id']; path = ROOT/'models/imagenet'/MODEL_FILES[model_id]
        digest = fingerprint(path)
        prefix = path.stem.rsplit('-', 1)[1]
        if not digest.startswith(prefix) or (spec['weight_sha256'] and spec['weight_sha256'] != digest):
            raise ValueError('Initial weight checksum mismatch')
        weights[model_id] = {'path': str(path.relative_to(ROOT)), 'sha256': digest,
                             'initialization': spec['initialization'], 'url': spec['weight_url']}
    binding = {'schema': 1, 'stage': 'source_fitting_only', 'protocol': config,
               'manifest': str(Path(manifest).resolve()), 'manifest_sha256': fingerprint(manifest),
               'audit_sha256': fingerprint(audit_path), 'assets_sha256': audit['assets_sha256'],
               'fitting_sample_ids': [r['sha256'] for r in fitting], 'feature_batch_size': 16,
               'weights': weights, 'code_sha256': {p: fingerprint(ROOT/p) for p in CODE_FILES},
               'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                               'torchvision': str(torchvision.__version__), 'processing': processing_environment(),
                               'platform': platform.platform(), 'cpu': platform.processor(), 'logical_cores': os.cpu_count()},
               'final_holdout_execution_enabled': False,
               'selection_rule': 'source development only; calibration only for fixed thresholds'}
    return binding, fitting


def feasibility(model, rows, batch_size=16):
    selected = [r for r in rows if r['split'] == 'dev'][:batch_size]
    values = []
    for row in selected:
        with Image.open(row['resolved_path']) as image: values.append(normalized_pixels(image))
    inputs = torch.stack(values)
    with torch.inference_mode():
        started = time.perf_counter(); output = model(inputs); seconds = time.perf_counter()-started
    return {'batch_size': len(inputs), 'feature_width': output.shape[1], 'finite': bool(torch.isfinite(output).all()),
            'forward_seconds': seconds, 'projected_all_fitting_forward_seconds': seconds/len(inputs)*len(rows),
            'note': 'Cold-batch development feasibility check, not a publication latency benchmark'}


def write_report(run, results):
    lines = ['# Journal source-fitting stage', '',
             'Only source train/development/calibration were scored. These are development results, not final test or external accuracy.', '',
             '| Configuration | Selected LR | Mean development AUROC | Seed | Calibration-selected logit threshold |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name, result in results.items():
        mean = result['candidate_mean_development_auroc'][result['selected_learning_rate']]
        for item in result['selected']:
            lines.append(f"| {name} | {result['selected_learning_rate']} | {mean:.4f} | {item['seed']} | {item['threshold_logit']:.6f} |")
    lines += ['', 'The pretrained encoders are frozen; three seeds measure linear-head fitting variability only.',
              'No research model was installed into the website. A fresh independently sourced holdout, final evaluation runner and full run freeze remain required.', '']
    (run/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def run_source(manifest, audit, run, execute=False):
    run = Path(run); run.mkdir(parents=True, exist_ok=True)
    lock = run/'run.lock'
    with lock.open('x', encoding='utf-8') as handle: handle.write(str(os.getpid()))
    status = {'stage': 'binding_source', 'complete': False, 'final_holdout_execution_enabled': False}
    started = time.perf_counter()
    def update(value):
        status.update(value); status['invocation_elapsed_seconds'] = time.perf_counter()-started
        atomic_json(run/'status.json', status); print(json.dumps(status), flush=True)
    try:
        config = json.loads(CONFIG.read_text(encoding='utf-8'))
        torch.set_num_threads(config['latency']['intraop_threads'])
        torch.set_num_interop_threads(config['latency']['interop_threads'])
        torch.use_deterministic_algorithms(True)
        binding, rows = build_binding(manifest, audit, config)
        # Bound cache and temporary-write disk growth before extraction starts.
        projected_cache_bytes = 3 * len(rows) * sum(WIDTHS.values()) * 4
        new_weight_bytes = (ROOT/'models/imagenet'/MODEL_FILES['vit_b16_linear']).stat().st_size
        existing_run_bytes = sum(p.stat().st_size for p in run.rglob('*') if p.is_file())
        if new_weight_bytes + projected_cache_bytes + existing_run_bytes > config['budgets']['new_model_cache_bytes']:
            raise ValueError('Projected model/cache footprint exceeds the specified stage budget')
        freeze = run/'development-freeze.json'
        if freeze.exists():
            if json.loads(freeze.read_text(encoding='utf-8')) != binding:
                raise ValueError('Development run inputs/code/environment differ; use a new run directory')
        else: atomic_json(freeze, binding)
        run_hash = digest_json(binding)
        results = {}; feasibility_results = {}; completed_extraction_seconds = 0.
        for model_id, record in binding['weights'].items():
            update({'stage': 'loading_encoder', 'model': model_id})
            model = load_encoder(model_id, record['sha256'])
            check = feasibility(model, rows); feasibility_results[model_id] = check
            atomic_json(run/'feasibility.json', feasibility_results)
            if check['feature_width'] != WIDTHS[model_id] or not check['finite']:
                raise ValueError('Encoder feasibility check failed')
            if execute:
                cache_binding = {'development_freeze_sha256': run_hash, 'model_id': model_id,
                                 'weight_sha256': record['sha256'], 'condition': 'baseline'}
                cache = extract_features(model, rows, run/model_id/'features.pt', cache_binding, WIDTHS[model_id],
                    budget_seconds=config['budgets']['feature_extraction_seconds']-completed_extraction_seconds,
                    progress=update)
                completed_extraction_seconds += cache['elapsed_seconds']
                del model; gc.collect()
                results[model_id] = fit_candidates(cache, rows, config['training'], run/model_id/'heads', progress=update)
                del cache; gc.collect()
            else:
                del model; gc.collect()
        if execute:
            write_report(run, results)
            registry = {'development_freeze_sha256': run_hash, 'models': {name: value['selected'] for name, value in results.items()},
                        'role': 'source-development selected heads; source-calibration thresholds',
                        'final_holdout_execution_enabled': False, 'validated_for_deployment': False}
            atomic_json(run/'selected-models.json', registry)
            update({'stage': 'source_fitting_completed', 'complete': True, 'model': None,
                    'completed_extraction_seconds': completed_extraction_seconds})
        else:
            update({'stage': 'feasibility_completed', 'complete': True, 'model': None})
    except Exception as exc:
        update({'stage': 'failed', 'complete': False, 'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/research/journal-source-v1/manifest.csv')
    parser.add_argument('--audit', type=Path, default=ROOT/'data/research/journal-source-v1/audit.json')
    parser.add_argument('--run', type=Path, default=ROOT/'output/research/journal-source-v1-20261103')
    parser.add_argument('--execute', action='store_true', help='Extract baseline source features and fit the specified heads')
    args = parser.parse_args(); run_source(args.manifest, args.audit, args.run, args.execute)
