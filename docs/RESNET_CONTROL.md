# ImageNet-pretrained ResNet18 control

Run `resnet18-imagenet-20261101` completed on 1 November 2026 at 19:00 IST. All 10 epochs and 3,982 held-out feature extractions finished. Training took 117.59 minutes. On 2,000 OpenForensics test crops, raw accuracy was 99.05%, calibrated accuracy 99.25%, and AUROC 0.9996. See the [source-domain report](../output/research/resnet18-imagenet-20261101/report.md).

A separate frozen-policy comparison on the already inspected 1,000-image Swappir subset is recorded in `output/research/resnet18-swappir-20261101/`. Its protocol fingerprints the model, source policies, source features and external manifest before extraction. No Swappir fitting or threshold adjustment is allowed. This is an exploratory cross-dataset comparison, not a new untouched holdout.

## Completed external comparison

The external run completed on 1 November 2026. Raw and frozen-calibrated accuracy were both **50.00%**, raw AUROC **0.4878**, with all 500 fake images missed. The frozen evidence-stability policy accepted all 1,000 predictions, with 50% accepted error. See [external results](../output/research/resnet18-swappir-20261101/results.md).

At threshold 0.5 the ViT and ResNet18 made exactly the same correct/incorrect decisions on the same 1,000 images. The paired accuracy difference is zero; its 500-draw connected-source/identity bootstrap interval is [0, 0] because every per-image correctness difference is zero. This does not establish general equivalence between the models. The comparison includes 223 connected groups and is saved in `comparison.json` beside the external results.

Thus replacing the deepfake-pretrained backbone with an ImageNet-pretrained, fully fine-tuned CNN did not resolve the observed domain failure under this protocol. Broader training domains and an untouched external holdout remain necessary; the experiment does not isolate a single causal explanation.

Reproduce the paired comparison with `.\.venv\Scripts\python.exe scripts/compare_external_models.py`. Four focused tests passed for paired-image matching, metadata rejection, missing/duplicate predictions, and frozen-policy evaluation. Frozen input fingerprints were verified before evaluation.

## Why this comparison

The previous deepfake-pretrained ViT failed on Swappir. This control starts from a general image-classification model, without that earlier deepfake-specific training. It isolates an alternative initialization/architecture under the same prepared OpenForensics split; it does not by itself address the need for broader training data. ImageNet identity/image overlap has not been audited, so “general-purpose pretrained” does not mean proven contamination-free.

Official source: [torchvision ResNet18 ImageNet-1K V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). The [official compatible versions](https://pytorch.org/get-started/previous-versions/) pair PyTorch 2.6.0 with torchvision 0.21.0. CPU torchvision 0.21.0+cpu was installed in the existing environment. Optional research requirements are recorded in `requirements-research.txt`.

Weights: `https://download.pytorch.org/models/resnet18-f37072fd.pth`, 46,830,571 bytes. The published filename hash prefix was verified; the locally recorded full SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Both protocol and checkpoints record provenance. The worker rejects changed initial weights.

## Fixed protocol

- 5,969 training, 991 development, 991 calibration, and 2,000 test crops; existing source-separated manifest.
- Fully fine-tune the ResNet18 encoder plus fresh classification/localization heads: 11,177,538 trainable parameters.
- Ten epochs, batch size 16, AdamW learning rate 0.0001, seed 42, four CPU threads; same class-independent augmentation and joint classification/BCE-mask/Dice loss as prior runs.
- Fixed epoch count; no test-driven epoch selection. Swappir is excluded from fitting and model selection.
- Preserve the entire crop by bilinear resizing to 224 by 224, maintaining mask coordinates. Convert shared pipeline input from [-1,1] to [0,1], then use ImageNet mean [0.485,0.456,0.406] and standard deviation [0.229,0.224,0.225]. This deliberately differs from the official ImageNet resize-to-256/center-crop recipe, which would require coordinated mask changes.
- Calibration and acceptance thresholds continue to use the source calibration split. Earlier OpenForensics test results were already inspected, so this comparison is exploratory, not an untouched final test. A new external holdout remains necessary.

No additional dataset acquisition was required. Model downloads and checkpoints are kept separately under `models/`; dataset storage remains within the authorized 15 GB. The application continues using its existing detector.

## Execution and resumption

Worker stages: training → held-out five-view feature extraction → calibration/reliability evaluation → report. Failures stop subsequent stages. Training saves each completed epoch; extraction saves every 100 samples. Keep the computer awake. Runtime is not yet established from a completed epoch; a single synthetic 16-image forward/backward batch took about 0.71 seconds, excluding disk I/O, checkpointing, and competing load.

- Status: `output/research/resnet18-imagenet-20261101/status.json`
- Log: `output/research/resnet18-imagenet-20261101/execution.log`
- Training progress: `models/research/openforensics-resnet18-imagenet-20261101.progress.json`
- Checkpoint: `models/research/openforensics-resnet18-imagenet-20261101.pt`
- Final artifacts: `output/research/resnet18-imagenet-20261101/features.json`, `results.json`, `report.md`

After verifying no worker/child process is still running, resume with:

```powershell
.\.venv\Scripts\python.exe scripts/run_research_experiment.py output/research/resnet18-imagenet-20261101
```

The lock prevents duplicate workers. An abrupt termination may leave a stale lock; check both worker and child processes before removing it. No completion notification is configured.

## Validation

All 66 regression tests passed, including normalization, encoder/head gradient propagation, checkpoint round-trip, verified local initialization, frozen-weight rejection, and existing resume/evaluation safeguards. Tests establish implementation behavior, not external accuracy.

This stage does not expand the training domains or acquire a new untouched external test set. Those remain required before interpreting a better source-domain score as improved generalization.
