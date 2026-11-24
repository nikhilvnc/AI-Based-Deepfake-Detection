# First OpenForensics CNN baseline

Run `cnn-baseline-20261031` trains a small CNN from scratch with classification and localization heads. Its fixed protocol uses 10 epochs, batch size 32, learning rate 0.0001, robust augmentation and seed 42. Training completed on 5,969 crops in 11.09 minutes on CPU.

The separate development, calibration and test partitions contain 991, 991 and 2,000 crops. All hyperparameters and the epoch count were fixed before test evaluation. This is a single-seed, within-dataset experiment with ground-truth face crops; it does not measure external generalization or the live application's performance.

## Measured results

On 2,000 held-out test crops, AUROC was **0.6146**, average precision **0.6115**, and accuracy at the fixed raw-score threshold of 0.5 was **58.10%**. This is a weak baseline.

The calibration F1-selected threshold was 0.3149 after Platt scaling. It produced **49.85% accuracy**, F1 0.6640 and a **99.40% false-positive rate**: almost every input was called fake. The F1 objective's behavior is reported without changing the protocol after seeing test results. A future protocol should specify the operational false-positive cost using development/calibration data.

No calibration acceptance threshold satisfied the configured Wilson upper error bound of 10% with at least 20 accepted samples. The resulting policy accepted **0 of 2,000** test predictions. This checkpoint is unsuitable for deployment.

At 25% coverage, evidence-stability ranking had 21.60% error versus 23.40% for prediction-disagreement ranking and 36.00% for base confidence. At 10% coverage, stability was slightly worse than disagreement (16.00% versus 15.50%). These exploratory point estimates do not establish a consistent or statistically significant stability benefit.

Fake-region IoU/Dice were 0.3558/0.4730. Only 10.2% of real crops received an empty predicted mask at the fixed mask threshold. Localization also needs improvement. The next stage is a pretrained control and adapter comparison, with development-only selection and an additional untouched external test set before generalization claims. The runtime app has not adopted this checkpoint.

## Saved files

- Checkpoint: `models/research/openforensics-cnn-baseline-20261031.pt`
- Fixed protocol: `output/research/cnn-baseline-20261031/protocol.json`
- Held-out features: `output/research/cnn-baseline-20261031/features.json`
- Machine-readable results: `output/research/cnn-baseline-20261031/results.json`
- Detailed report: [report.md](../output/research/cnn-baseline-20261031/report.md)

## Reproduce or resume

```powershell
.\.venv\Scripts\python.exe scripts/train_research.py data/research/openforensics/prepared/manifest.csv --backbone cnn --augment --epochs 10 --batch-size 32 --threads 4 --seed 42 --output models/research/openforensics-cnn-baseline-20261031.pt --resume
.\.venv\Scripts\python.exe scripts/extract_research.py data/research/openforensics/prepared/manifest.csv --checkpoint models/research/openforensics-cnn-baseline-20261031.pt --output output/research/cnn-baseline-20261031/features.json --resume
.\.venv\Scripts\python.exe scripts/evaluate_research.py output/research/cnn-baseline-20261031/features.json --output output/research/cnn-baseline-20261031/results.json
.\.venv\Scripts\python.exe scripts/summarize_research.py output/research/cnn-baseline-20261031 --checkpoint models/research/openforensics-cnn-baseline-20261031.pt
```

Omit `--resume` and choose a new output path for a fresh training run. Existing checkpoints and extracted features are protected against accidental overwrite. Resume requires matching data and configuration.

The regression suite passed 56 tests, including exact epoch-boundary training resumption, feature extraction resumption, and threshold-selection equivalence. Software tests do not establish detector accuracy.
