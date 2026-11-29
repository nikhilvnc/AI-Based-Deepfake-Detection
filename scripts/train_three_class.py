"""Frozen-feature three-class pilot. Preserve original checkpoints and UI."""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from research.three_class import CLASSES, metrics, baseline
from scripts.prepare_three_class import ROOT, OUT, dump, digest


def main():
    if (OUT/'results.json').exists(): raise ValueError('Completed results exist; preserve them')
    rows=json.loads((OUT/'manifest.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    manifest_sha=digest((OUT/'manifest.json').read_bytes())
    for r in rows:
        if digest(Path(r['path']).read_bytes())!=r['prepared_sha256']: raise ValueError('Input changed')
    groups={}
    for r in rows:
        groups.setdefault(r['group'],set()).add(r['split'])
    if any(len(s)>1 for s in groups.values()): raise ValueError('Group leakage')
    for split in ('train','dev','test'):
        if {r['label'] for r in rows if r['split']==split}!=set(CLASSES): raise ValueError('Missing class')
    torch.set_num_threads(2); torch.manual_seed(protocol['seed'])
    from backend.general_detector import general_detector, MODEL_DIR, MODEL_ID, REVISION
    implementation={'manifest_sha256':manifest_sha,'protocol_sha256':digest((OUT/'protocol.json').read_bytes()),
                    'encoder_sha256':digest((MODEL_DIR/'model.safetensors').read_bytes()),
                    'normalization':'Per-feature train mean and sample standard deviation, minimum std .01; saved in candidate',
                    'pooling':'mean of final patch tokens, matching existing SigLIP classifier',
                    'feature_batch_size':8,'cpu_threads':2,'torch_version':str(torch.__version__),
                    'scope':'Prepared 224x224 RGB inputs for both systems; not a full-resolution upload benchmark',
                    'code_sha256':{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in [Path(__file__),ROOT/'research/three_class.py',ROOT/'scripts/prepare_three_class.py']}}
    implementation_path=OUT/'implementation-freeze.json'
    if implementation_path.exists() and json.loads(implementation_path.read_text())!=implementation:
        raise ValueError('Training implementation changed; create a new run instead')
    if not implementation_path.exists(): dump(implementation_path,implementation)
    general_detector.predict_many([Image.new('RGB',(224,224))])
    encoder=general_detector.model
    encoder.requires_grad_(False)
    featurepath=OUT/'features.pt'
    if featurepath.exists():
        cache=torch.load(featurepath,weights_only=True)
        if cache['manifest_sha256']!=manifest_sha: raise ValueError('Stale feature cache')
        x=cache['features']
    else:
        values=[]; start=time.perf_counter()
        with torch.inference_mode():
            for offset in range(0,len(rows),8):
                batch=[]
                for r in rows[offset:offset+8]:
                    with Image.open(r['path']) as im: batch.append(im.convert('RGB'))
                inputs=general_detector.processor(images=batch,return_tensors='pt')
                values.append(encoder.vision_model(**inputs).last_hidden_state.mean(1).detach().clone())
                if offset%80==0: print(f'Features {offset}/{len(rows)}',flush=True)
        x=torch.cat(values)
        torch.save({'features':x,'manifest_sha256':manifest_sha,'seconds':time.perf_counter()-start},featurepath)
    # Clone outside inference mode to allow linear-head autograd.
    x=x.clone(); y=torch.tensor([CLASSES.index(r['label']) for r in rows])
    ix={s:torch.tensor([i for i,r in enumerate(rows) if r['split']==s]) for s in ('train','dev','test')}
    mean=x[ix['train']].mean(0); std=x[ix['train']].std(0).clamp_min(.01); x=(x-mean)/std
    checkpoint=OUT/'candidate.pt'
    if not checkpoint.exists():
        head=torch.nn.Linear(x.shape[1],3)
        counts=torch.bincount(y[ix['train']],minlength=3).float(); weights=counts.sum()/(3*counts)
        lossfn=torch.nn.CrossEntropyLoss(weight=weights)
        optimizer=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.001)
        best=(-1.,float('-inf')); history=[]
        for epoch in range(1,101):
            head.train(); optimizer.zero_grad(); loss=lossfn(head(x[ix['train']]),y[ix['train']]); loss.backward(); optimizer.step()
            head.eval()
            with torch.no_grad():
                logits=head(x[ix['dev']]); devloss=float(lossfn(logits,y[ix['dev']]))
                m=metrics(y[ix['dev']].tolist(),logits.argmax(1).tolist())
            history.append({'epoch':epoch,'train_loss':float(loss.detach()),'dev_loss':devloss,'dev_macro_f1':m['macro_f1']})
            rank=(m['macro_f1'],-devloss)
            if rank>best:
                best=rank
                torch.save({'state_dict':head.state_dict(),'mean':mean,'std':std,'classes':list(CLASSES),'epoch':epoch,
                            'manifest_sha256':manifest_sha,'model_id':MODEL_ID,'revision':REVISION,
                            'encoder_sha256':digest((MODEL_DIR/'model.safetensors').read_bytes()),'feature_pooling':'last_hidden_state.mean(1)'},checkpoint)
        dump(OUT/'training-history.json',history)
    saved=torch.load(checkpoint,weights_only=True)
    if saved['manifest_sha256']!=manifest_sha: raise ValueError('Stale candidate')
    if saved['encoder_sha256']!=digest((MODEL_DIR/'model.safetensors').read_bytes()): raise ValueError('Encoder changed')
    head=torch.nn.Linear(x.shape[1],3); head.load_state_dict(saved['state_dict']);head.eval()
    freeze={'checkpoint_sha256':digest(checkpoint.read_bytes()),'manifest_sha256':manifest_sha,
            'protocol_sha256':digest((OUT/'protocol.json').read_bytes()),'selected_epoch':saved['epoch'],
            'selection':'Development macro F1; loss breaks ties. Test not used for selection.',
            'code_sha256':{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in [Path(__file__),ROOT/'research/three_class.py',ROOT/'backend/unified.py']}}
    frozen=OUT/'evaluation-freeze.json'
    if frozen.exists() and json.loads(frozen.read_text())!=freeze: raise ValueError('Frozen evaluation inputs changed')
    if not frozen.exists(): dump(frozen,freeze)
    predictions=[]; summaries={}
    cachepath=OUT/'baseline-cache.json'
    cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
    for split in ('dev','test'):
        ids=ix[split].tolist()
        with torch.no_grad(): logits=head(x[ix[split]]); probs=logits.softmax(1); labels=logits.argmax(1).tolist()
        before=[]; forced=[]
        for offset,i in enumerate(ids):
            r=rows[i]; key=r['prepared_sha256']
            if key not in cache:
                try:
                    with Image.open(r['path']) as im: value=baseline(im.convert('RGB'))
                    cache[key]=value
                except Exception as e:
                    cache[key]={'prediction':-1,'forced_prediction':-1,'error':type(e).__name__+': '+str(e)}
                dump(cachepath,cache)
            b=cache[key];before.append(b['prediction']);forced.append(b['forced_prediction'])
            predictions.append({'sha256':key,'label':r['label'],'group':r['group'],'split':split,'source_url':r['source_url'],
                                'baseline':b,'candidate_prediction':labels[offset],'candidate_logits':logits[offset].tolist(),'candidate_probabilities':probs[offset].tolist()})
            if (offset+1)%10==0:print(f'{split} baseline {offset+1}/{len(ids)}',flush=True)
        ys=y[ix[split]].tolist()
        summaries[split]={'before_deployed_policy':metrics(ys,before),'before_forced_channels':metrics(ys,forced),'after_candidate':metrics(ys,labels)}
    gates={s: summaries[s]['after_candidate']['macro_f1']>=.8 and
               min(v['recall'] for v in summaries[s]['after_candidate']['per_class'].values())>=.7 and
               summaries[s]['after_candidate']['accuracy']-summaries[s]['before_deployed_policy']['accuracy']>=.03 for s in summaries}
    result={'summaries':summaries,'counts':dict(Counter(r['split']+'/'+r['label'] for r in rows)),
            'numerical_gates':gates,'promoted':False,
            'promotion_reason':('Candidate failed the predeclared numerical gate(s): '+', '.join(s for s,passed in gates.items() if not passed)+'. Current model retained.'
                                if not all(gates.values()) else 'Numerical pilot gates passed, but independent real/deepfake-domain verification is still required before activation.'),
            'checkpoint_sha256':freeze['checkpoint_sha256'],'predictions':predictions,'limitations':protocol['limitations'],
            'google_images_holdout_completed':False,'journal_artifacts_modified':False}
    dump(OUT/'results.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='predictions'},indent=2),flush=True)


if __name__=='__main__':main()
