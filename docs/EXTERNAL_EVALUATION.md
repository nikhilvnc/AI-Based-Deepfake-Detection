# External evaluation: Swappir GPEN LFW/SimSwap

Completed on 1 November 2026 at 16:24 IST. Raw and frozen-calibrated accuracy were both **50.00%** on 1,000 images: every fake was missed. The acceptance policy accepted every prediction. See [failure investigation](EXTERNAL_FAILURE_ANALYSIS.md) for reproducibility, preprocessing, original-classifier and face-cropping diagnostics. This result does not support deployment.

The subsequent [ImageNet-pretrained ResNet18 comparison](RESNET_CONTROL.md) is also complete: 50.00% external accuracy and every fake missed. Its model and source policies were frozen before external extraction. It produced the same binary decisions as the ViT at threshold 0.5; changing backbone alone did not resolve this failure.

Run `swappir-external-20261101` was launched on 1 November 2026. The background worker acquires a small public subset, extracts five-view model features, then evaluates using the existing OpenForensics calibration and reliability models. No training or threshold tuning occurs on the external subset.

## Source and selection

The publisher's [Swappir repository](https://huggingface.co/datasets/Sumsub/Swappir) provides the archives directly. The dataset card lists CC BY-NC 4.0 and notes that third-party components retain their own terms. This local subset is for noncommercial research, not redistribution. See the [publisher's code](https://github.com/sumsub/Deepfake-Detectors-in-the-Wild) and [paper](https://arxiv.org/abs/2507.21905).

Pinned repository revision: `02bf824fdd87577979105718d066d30aae780dca`.

- `GPEN_lfw_real.zip`: remote archive size 799,857,680 bytes.
- `GPEN_lfw_SimSwap.zip`: remote archive size 794,014,821 bytes.
- Only selected ZIP members and archive indexes are downloaded; the full archives are not stored.
- Select 500 unique target images by SHA-256 order of the fixed seed prefix and swap filename. Pair each fake with its target real, for 1,000 images total. Selection does not use detector scores.
- Donor and target source IDs and identities are parsed from archive filenames. All rows are external test data; uncertainty uses connected source/identity groups.
- Both classes have GPEN enhancement. The real label means no face swap; it does not assert an untouched photograph. This subset is one specific domain-shift test, not the full Swappir benchmark.
- Use supplied portraits, with existing model resizing to 224 pixels. No new face detector or localization ground truth is introduced.

Selected members receive ZIP CRC32 checks, SHA-256 records, decode checks, and duplicate/exact OpenForensics byte-overlap checks. Full-archive SHA-256 verification is not claimed. The combined `data/research` storage is checked against 15,000,000,000 bytes. Expected additional storage is roughly tens of megabytes.

## Frozen evaluation

The protocol fingerprints the completed adapter checkpoint, source-domain result artifact and source-domain features before acquisition. Each stage verifies these files again. The external evaluator calls only prediction and metric functions: calibration, classification threshold, reliability coefficients, and acceptance thresholds are loaded unchanged. Source-image overlap and checkpoint mismatches are rejected. No external mask-IoU claim is made.

The [backbone card](https://huggingface.co/dima806/deepfake_vs_real_image_detection) links its training notebook but does not establish a complete source/identity overlap audit. Its current card also warns about concept drift. The pinned local card has no full training-source inventory. Consequently external pretraining overlap and near duplicates remain unknown; successful evaluation would still not prove deployment readiness.

## Progress and artifacts

- Live stage: `output/research/swappir-external-20261101/status.json`
- Log: `output/research/swappir-external-20261101/execution.log`
- Fixed protocol: `output/research/swappir-external-20261101/protocol.json`
- Prepared data and audit: `data/research/swappir/manifest.csv` and `audit.json` after acquisition.
- Final outputs: `output/research/swappir-external-20261101/results.json` and `results.md` after completion.

The computer must remain awake. A failed stage stops evaluation and records the error. Selected source files are cached and verified on reuse; feature extraction resumes from its last 100-row checkpoint. To resume a stopped worker:

```powershell
.\.venv\Scripts\python.exe scripts/run_external_experiment.py
```

Do not run two workers concurrently. If an abrupt termination leaves `run.lock`, verify the worker and its child processes have exited before removing that stale lock. No automatic completion notification is configured.

Validation: 13 relevant tests passed, covering deterministic source pairing, frozen external policies, overlap rejection, existing research metrics, and orchestration safeguards. The application has not been switched to the research checkpoint.
