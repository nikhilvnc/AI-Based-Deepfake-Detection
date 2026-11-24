"""Score-only CPU timing on fixed source-development inputs; no holdout access."""
import gc
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.journal_training import WIDTHS, atomic_json, load_encoder, normalized_pixels
from research.protocol import fingerprint, load_manifest
from scripts.run_journal_development_matrix import verify_training


def benchmark():
    output = ROOT / 'output/research/journal-cpu-20261103'
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'output/research/journal-source-v1-20261103'
    freeze, registry = verify_training(source)
    rows = sorted([r for r in load_manifest(Path(freeze['manifest'])) if r['split'] == 'dev'], key=lambda r: r['sha256'])[:16]
    raw = [r['resolved_path'].read_bytes() for r in rows]
    hardware = {'platform': platform.platform(), 'processor': platform.processor(), 'logical_cores': os.cpu_count()}
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            hardware['cpu_model'] = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in
                ('total_physical', 'available_physical', 'total_page', 'available_page', 'total_virtual', 'available_virtual', 'extended')]
        memory = Memory(); memory.length = ctypes.sizeof(Memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            hardware['ram_bytes'] = memory.total_physical
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    plan = {'role': 'source-development CPU timing only', 'samples': [r['sha256'] for r in rows],
            'hardware': hardware, 'python': platform.python_version(), 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'numpy': np.__version__, 'pillow': Image.__version__,
            'intraop_threads': 4, 'interop_threads': 1, 'batch_sizes': [1, 16], 'warmup': 10, 'repetitions': 100,
            'configuration': 'one frozen encoder plus all three selected heads; shared encoder execution',
            'modes': ['loaded_tensor_score_only', 'memory_decode_resize_normalize_and_score'],
            'disk_io_in_timed_region': False, 'model_loading_in_timed_region': False,
            'selected_registry_sha256': fingerprint(source / 'selected-models.json'),
            'code_sha256': fingerprint(Path(__file__)), 'final_holdout_execution_enabled': False}
    atomic_json(output / 'timing-plan.json', plan)
    def make_input(size):
        images = []
        for content in raw[:size]:
            with Image.open(io.BytesIO(content)) as image: images.append(normalized_pixels(image))
        return torch.stack(images)
    results = {}
    for model, items in registry['models'].items():
        started = time.perf_counter()
        encoder = load_encoder(model, freeze['weights'][model]['sha256'])
        heads = []
        for item in items:
            head = nn.Linear(WIDTHS[model], 1)
            head.load_state_dict(torch.load(source / model / 'heads' / item['checkpoint'], map_location='cpu', weights_only=True)['state_dict'])
            heads.append(head.eval())
        loading = time.perf_counter() - started
        result = {'loading_and_weight_verification_seconds': loading, 'measurements': []}
        for size in plan['batch_sizes']:
            prepared = make_input(size)
            for mode in plan['modes']:
                elapsed = []
                for iteration in range(plan['warmup'] + plan['repetitions']):
                    tick = time.perf_counter()
                    inputs = prepared if mode == 'loaded_tensor_score_only' else make_input(size)
                    with torch.inference_mode():
                        features = encoder(inputs)
                        scores = torch.cat([head(features) for head in heads], dim=1)
                    seconds = time.perf_counter() - tick
                    if not torch.isfinite(scores).all(): raise ValueError('Nonfinite development timing scores')
                    if iteration >= plan['warmup']: elapsed.append(seconds)
                measurement = {'batch_size': size, 'mode': mode, 'repetitions_seconds': elapsed,
                               'median_seconds_per_batch': float(np.median(elapsed)),
                               'p95_seconds_per_batch': float(np.quantile(elapsed, .95)),
                               'throughput_images_per_second': float(size / np.mean(elapsed))}
                result['measurements'].append(measurement)
                atomic_json(output / 'progress.json', {'model': model, 'batch_size': size, 'mode': mode, 'complete': False})
                print(json.dumps({k: v for k, v in measurement.items() if k != 'repetitions_seconds'} | {'model': model}), flush=True)
        results[model] = result; atomic_json(output / 'results.json', results)
        del encoder, heads; gc.collect()
    atomic_json(output / 'status.json', {'complete': True, 'models': list(results), 'final_holdout_execution_enabled': False})


if __name__ == '__main__': benchmark()
