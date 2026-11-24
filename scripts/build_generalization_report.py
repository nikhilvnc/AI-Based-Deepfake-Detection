"""Render the completed audit metrics as a readable report without changing baselines."""
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/research/generalization-audit-20261101'


def run():
    data=json.loads((OUT/'metrics.json').read_text())
    number=lambda x:'N/A' if x is None else f'{x:.4f}'
    lines=['# Generalization results — audit stage','',
        'Completed measurements as of 1 November 2026. No new improved model has been trained under the audit request. Existing tests are already inspected; all cross-model comparisons here are exploratory.','',
        '## Detection and class-specific behavior','',
        'All sets are balanced by class, so accuracy equals balanced accuracy. Fake is the positive class. Precision is unavailable when no fake predictions exist. PR area means step-integral average precision (AP).','',
        '| Model/domain | Policy | Accuracy / balanced | Fake precision | Fake recall | Fake F1 | Real specificity | AUROC | AP |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,policies in data.items():
        for policy,m in policies.items():
            lines.append('| '+name+' | '+policy+' | '+' | '.join(number(m[k]) for k in ['accuracy','fake_precision','fake_recall','f1','real_recall','auroc','average_precision'])+' |')
    lines+=['','Improved-model rows: **not run; pending approval**. Original live-app ViT has only the earlier 32-image external spot check in this investigation (50%, all real); do not confuse that with the fully evaluated research ViT adapter.','',
        '## Confusion matrices, calibration and uncertainty','',
        'Confusion order is TP / FP / TN / FN. Accuracy intervals use 500 bootstrap resamples of connected source/identity groups, seed 42. They describe observed clusters; they do not incorporate unknown identity relationships, model-selection reuse or population/domain uncertainty.','',
        '| Model/domain | Policy | TP / FP / TN / FN | FPR | FNR | Brier | ECE | Accuracy 95% interval |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | --- |']
    for name,policies in data.items():
        for policy,m in policies.items():
            confusion=' / '.join(str(m[k]) for k in ('tp','fp','tn','fn'))
            ci='–'.join(f'{v:.4f}' for v in m['accuracy_group_ci'])
            lines.append(f'| {name} | {policy} | {confusion} | '+ ' | '.join(number(m[k]) for k in ('fpr','fnr','brier','ece'))+f' | {ci} |')
    lines+=['','Real-class precision/F1, sensitivity/specificity bootstrap intervals, probability quantiles, histogram counts and reliability bin counts are in [metrics.json](output/research/generalization-audit-20261101/metrics.json). AUROC/AP confidence intervals were not computed in this audit; no significance claim is based on their small differences.','',
        '![Fake-probability reliability diagrams](output/research/generalization-audit-20261101/reliability-diagrams.svg)','',
        'The diagrams compare mean predicted fake probability with observed fake frequency, not probability of correctness. The diagonal is ideal calibration; empty bins are omitted. ECE depends on the ten fixed bins.','',
        '## Selective prediction and paired external comparison','',
        '| Model | External accepted | Coverage | Error among accepted | Frozen reliability threshold |','| --- | ---: | ---: | ---: | ---: |']
    for label,directory in [('ViT adapter','swappir-external-20261101'),('ResNet18','resnet18-swappir-20261101')]:
        r=json.loads((ROOT/f'output/research/{directory}/results.json').read_text())['ablations']['evidence_stability']
        lines.append(f'| {label} | {r["accepted"]} | {r["coverage"]:.2%} | {r["accepted_error"]:.2%} | {r["acceptance_threshold"]:.6f} |')
    lines+=['','Both make identical binary decisions at raw threshold 0.5 on the same 1,000 samples. Paired accuracy difference is 0, clustered interval [0,0], across 223 connected groups. This degeneracy follows from identical correctness vectors, not proof that the model score functions or future performance are equivalent. The external accuracy interval [0.5,0.5] also follows from balanced real/fake source pairs with all-real predictions.','',
        '## Training cost and observed history','',
        '| Model | Epochs | CPU minutes | Last joint loss | Last augmented training accuracy |','| --- | ---: | ---: | ---: | ---: |']
    checkpoint_names={'CNN':'cnn-baseline-20261031','ViT adapter':'vit-adapter-20261031','ResNet18':'resnet18-imagenet-20261101'}
    history={}
    for label,name in checkpoint_names.items():
        checkpoint=ROOT/f'models/research/openforensics-{name}.pt'
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        result=json.loads((ROOT/f'output/research/{name}/results.json').read_text())
        assert fingerprint(checkpoint)==result['checkpoint_sha256']
        log=saved['log']; history[label]=log;last=log[-1]
        lines.append(f'| {label} | {saved["epochs"]} | {last["elapsed_seconds"]/60:.2f} | {last["loss"]:.4f} | {last["train_accuracy"]:.2%} |')
    (OUT/'training-history.json').write_text(json.dumps(history,indent=2))
    lines+=['','No epoch-level development curves or separate classification/mask/Dice loss histories were logged. They are unavailable rather than inferred from total loss. New pilot timing is an estimate, not a completed result.','',
        '## Controlled diagnostic results','',
        '- Full prepared-image audit: 10,951 decodes, no exact decoded-pixel duplicates. Perceptual candidate review supports three development/calibration scene-near-duplicate pairs; no train/test near-duplicate was visually confirmed in this limited screen.',
        '- ResNet diagnostic: first 16 real/16 fake source-dev and external rows, five views. Source accuracy 96.875% and fake recall 100% under each view; external accuracy 50% and fake recall 0% under each view. These 64 examples do not replace the full benchmark.',
        '- Existing ViT reinference: max saved-score difference 2.69e-7; official preprocessing difference zero. Existing external face-crop check remains 50%.',
        '- All eight frozen protocol file checks passed. Three trained checkpoints were additionally matched to result hashes while building this report.',
        '- Regression suite: 72 passed and 1 strict expected failure documenting the source-token guard defect. No selected improvement has been implemented or trained yet.','',
        '## Important limits','',
        'One seed per baseline; narrow selected domains; same-source unknown identities; observed dev/cal near duplicates; inspected test sets; coarse face masks; no full video-level research validation; unknown original ViT pretraining overlap; no full ImageNet overlap audit. No new untouched final external set is available. See [ROOT_CAUSE_ANALYSIS.md](ROOT_CAUSE_ANALYSIS.md) for evidence classifications and [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) for the approval-gated experiment.','']
    (ROOT/'GENERALIZATION_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print('GENERALIZATION_RESULTS.md written; three checkpoint hashes verified')


if __name__=='__main__':run()
