# Frozen ViT adapter experiment

Completed on 1 November 2026 at 15:08 IST as `vit-adapter-20261031`. All 10 epochs and 3,982 held-out feature extractions finished. On 2,000 test crops, raw accuracy was 99.40% (12 errors), AUROC 0.9992, and calibrated accuracy 99.35%. Training elapsed time was 465.30 minutes. The [full report](../output/research/vit-adapter-20261031/report.md) includes calibration and localization results. These within-dataset results do not establish external generalization.

The next [external evaluation](EXTERNAL_EVALUATION.md) uses frozen weights and policies on a deterministic Swappir subset.

The protocol is fixed at 10 epochs, batch size 8, learning rate 0.0001, seed 42, robust augmentation and four CPU threads. It uses the same 5,969 training crops and independent 991 development, 991 calibration and 2,000 test crops. The frozen local ViT supplies token features; 100,674 adapter and head parameters are trainable. No additional dataset downloads are required.

The local backbone is `dima806/deepfake_vs_real_image_detection` at revision `3dbad027299b3fd3c100a452fd7ef2549a0c54f3`. It was already trained for deepfake detection, and original training-data overlap is unknown. The CNN test results have already been inspected. Therefore this shared-test comparison is exploratory, not an untouched external validation or a clean general-purpose pretraining control.

## Automatic execution

The background worker runs training, four-probe feature extraction, calibration/reliability evaluation and report generation sequentially. A failed stage stops subsequent stages and records the error. Training saves at epoch boundaries; extraction saves every 100 samples. The app continues using its existing model.

- Protocol: `output/research/vit-adapter-20261031/protocol.json`
- Worker status: `output/research/vit-adapter-20261031/status.json`
- Execution log: `output/research/vit-adapter-20261031/execution.log`
- Training progress: `models/research/openforensics-vit-adapter-20261031.progress.json`
- Checkpoint after the first completed epoch: `models/research/openforensics-vit-adapter-20261031.pt`
- Results and report after successful completion: `output/research/vit-adapter-20261031/results.json` and `report.md`

The machine must remain awake for the worker to progress. CPU execution is expected to take several hours; the actual progress file is authoritative. No automatic completion notification has been configured.

To resume a stopped worker from the project root:

```powershell
.\.venv\Scripts\python.exe scripts/run_research_experiment.py output/research/vit-adapter-20261031
```

Do not start a second worker while one is active. `run.lock` prevents concurrent writers. Following an abrupt process termination, verify that the recorded worker and its training/extraction child have exited before removing a stale lock. Resumption reuses completed epochs and matching extracted features.

Three orchestration tests verify stage order and resume arguments, stopping on failure, and duplicate-worker/changed-manifest rejection. The existing model training tests cover epoch-boundary reproducibility.
