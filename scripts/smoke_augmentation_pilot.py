"""Real ResNet optimizer/save/load/resume smoke on synthetic data; deletes temporary weights."""
import json
from pathlib import Path
import sys
import tempfile
import time
import ctypes
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_augmentation_pilot import fixture_manifest
from scripts.train_augmentation_pilot import train
from research.model import load_checkpoint
from research.pilot import batch_tensors
from research.protocol import load_manifest

ROOT=Path(__file__).resolve().parents[1]


def run():
    start=time.perf_counter();tmp=ROOT/'tmp';tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='augmentation-smoke-',dir=tmp) as directory:
        directory=Path(directory).resolve()
        assert directory.is_relative_to(tmp.resolve())
        manifest=fixture_manifest(directory);a=directory/'resume.pt';b=directory/'full.pt'
        train(manifest,a,'mild',epochs=1,batch_size=2)
        train(manifest,a,'mild',epochs=2,batch_size=2)
        train(manifest,b,'mild',epochs=2,batch_size=2)
        x=torch.load(a,weights_only=True);y=torch.load(b,weights_only=True)
        assert all(torch.equal(v,y['state_dict'][k]) for k,v in x['state_dict'].items())
        assert [r['loss'] for r in x['log']]==[r['loss'] for r in y['log']]
        model,_=load_checkpoint(a)
        with torch.inference_mode():
            logits,maps=model(batch_tensors(load_manifest(manifest)[:2])[0])
        assert torch.isfinite(logits).all() and torch.isfinite(maps).all()
        # A real batch-16 backward pass verifies the intended batch fits RAM.
        del x,y,model
        from research.model import EvidenceDetector
        model=EvidenceDetector('resnet18');model.train()
        logits,maps=model(torch.zeros(16,3,224,224));(logits.square().mean()+maps.square().mean()).backward()
        assert model.encoder[0].weight.grad is not None
        class Counters(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        counter=Counters();counter.cb=ctypes.sizeof(counter)
        ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
        ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()),ctypes.byref(counter),counter.cb)
        report={'status':'passed','exact_resnet_epoch_resume':True,'batch16_backward':True,'finite_inference':True,
            'elapsed_seconds':time.perf_counter()-start,'peak_working_set_bytes':counter.PeakWorkingSetSize if ok else None,
            'note':'Synthetic plumbing only; no detector accuracy claim. Temporary checkpoints removed.'}
    output=ROOT/'output/research/pilot-smoke-20261102.json';output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':run()
