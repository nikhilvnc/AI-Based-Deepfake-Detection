"""Create a readable experiment report from measured research outputs."""
import argparse
import json
from pathlib import Path

import torch


def summarize(run_dir,checkpoint_path):
    result=json.loads((run_dir/'results.json').read_text(encoding='utf-8'))
    protocol=json.loads((run_dir/'protocol.json').read_text(encoding='utf-8'))
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    metric=lambda value:'Unavailable' if value is None else f'{value:.4f}'
    lines=[f'# OpenForensics {protocol["backbone"]} experiment','',
           'Within-dataset experiment. This report contains measured results, not deployment validation.','',
           '## Fixed protocol','',
           f'- Run: `{protocol["run"]}`',
           f'- Backbone: {protocol["backbone"]}; robust augmentation enabled.',
           f'- {checkpoint["epochs"]} epochs, batch size {protocol["batch_size"]}, learning rate {protocol["lr"]}, seed {protocol["seed"]}.',
           '- Samples: 5,969 training; 991 development; 991 calibration; 2,000 test.',
           '- Calibration and thresholds use calibration data; reliability uses development data with source-group cross-fitting.',
           '- Training settings and epoch count were fixed before test evaluation.',
           f'- Training elapsed: {checkpoint["log"][-1]["elapsed_seconds"]/60:.2f} minutes on CPU.',
           f'- Checkpoint SHA-256: `{result["checkpoint_sha256"]}`',
           f'- Manifest SHA-256: `{result["manifest_sha256"]}`','',
           '## Held-out detection','',
           '| Metric | Raw score, threshold 0.5 | Calibrated score, F1-selected threshold |',
           '| --- | ---: | ---: |']
    for name in ('auroc','average_precision','f1','fpr','fnr','brier','ece','threshold'):
        lines.append(f'| {name} | {metric(result["raw_test"][name])} | {metric(result["test"][name])} |')
    for key,label in [('raw_test','Raw'),('test','Calibrated')]:
        m=result[key]
        lines.append(f'\n{label} accuracy: {(m["tp"]+m["tn"])/m["scored"]:.2%}; confusion counts TP={m["tp"]}, FP={m["fp"]}, TN={m["tn"]}, FN={m["fn"]}.')
    lines.extend(['',f'Overall calibrated classification error, source-bootstrap 95% interval: {result["test"]["error_source_bootstrap_95ci"]}.',
        'Average precision is the step-integral PR measure. The selected threshold maximizes calibration F1, not accuracy.','',
        '## Selective risk at matched coverage','',
        'Risk is the fraction of incorrect accepted predictions. Lower is better. These are point estimates; paired confidence intervals and external replication remain necessary.','',
        '| Ranking method | 10% coverage | 25% | 50% | 75% | 100% |',
        '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name,ablation in result['ablations'].items():
        points=ablation if isinstance(ablation,list) else ablation['risk_coverage']
        lines.append('| '+name+' | '+' | '.join(f'{p["risk"]:.2%}' for p in points)+' |')
    policy=result['selective_policy']
    lines.extend(['',f'Configured acceptance policy: {policy["test_accepted"]}/2,000 test predictions accepted ({policy["test_coverage"]:.2%} coverage).',
                  f'Accepted error: {metric(policy["test_accepted_error"])}. Reliability acceptance threshold: {policy["acceptance_threshold"]}.',
                  'If no calibration operating point passes the configured risk bound, the policy abstains on all inputs.','',
                  '## Localization','',
                  '| Ground-truth class | IoU | Dice |','| --- | ---: | ---: |'])
    for label,values in result['localization_by_class'].items():
        lines.append(f'| {label} | {values["iou"]:.4f} | {values["dice"]:.4f} |')
    lines.extend(['','Masks mark forged face regions rather than exact changed pixels. Empty predicted and ground-truth masks score 1 for IoU/Dice; class-separated results are therefore essential.','',
                  '## Training history','',
                  '| Epoch | Joint loss | Augmented training accuracy |','| --- | ---: | ---: |'])
    for row in checkpoint['log']:
        lines.append(f'| {row["epoch"]} | {row["loss"]:.4f} | {row["train_accuracy"]:.2%} |')
    lines.extend(['','## Limits and next comparison','',
                  '- Single seed and one prepared subset. This is not a GenD reproduction.',
                  {'cnn': '- The CNN is trained from scratch, not a pretrained CNN control.',
                   'resnet18': '- ResNet18 starts from torchvision ImageNet-1K V1 weights and is fully fine-tuned. Crop-preserving resize differs from the original ImageNet center-crop recipe. Identity and image overlap with ImageNet have not been audited.',
                   'vit_adapter': '- The frozen ViT was previously trained for deepfake detection. Original pretraining overlap is unknown; this is not a clean general-purpose pretrained control.'}[checkpoint['backbone']],
                  '- Known source images are separated, but identity separation and all near-duplicate relationships are unverified.',
                  '- Crops use ground-truth face boxes; these results do not measure upload face-detection coverage or video performance.',
                  '- The application has not adopted this checkpoint or its thresholds. External evaluation is still required.',
                  '- Further comparisons require development-only selection, a clean pretrained control, and an additional untouched external test set.',
                  '- Stability gains on this single test subset, if any, are exploratory and do not establish novelty or generalization.',''])
    output=run_dir/'report.md'
    output.write_text('\n'.join(lines),encoding='utf-8')
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    summarize(args.run_dir,args.checkpoint)
