# VeriTrace research implementation

> Scope update, 3 November 2026: this is a historical implementation record, not the current forward work plan. The user adopted [JOURNAL_SCOPE_REVIEW.md](JOURNAL_SCOPE_REVIEW.md); use [JOURNAL_ALIGNMENT.md](JOURNAL_ALIGNMENT.md) for current priorities. Earlier pending statuses, reliability/fusion extensions, whole-scene generation and video work below do not define the journal scope. Preserve historical results and consult final run artifacts for their completed status.

Status, 31 October 2026: executable research foundation and an audited OpenForensics subset with 9,951 labeled crops and aligned face-region masks. The first small CNN completed 10 epochs on 5,969 training crops. See `BASELINE_RESULTS.md` for its held-out evaluation status and artifacts. Cross-dataset generalization remains untested. The earlier five-day application remains available. Its attribution maps are not the new research model's localization masks.

## Implemented

An ImageNet-pretrained ResNet18 control with a fully trainable encoder and aligned classification/localization heads has been added and launched. See [fixed protocol and execution details](RESNET_CONTROL.md). The implementation passed the 66-test regression suite; empirical results are pending.

The first external experiment failed: 50% accuracy on Swappir with every fake missed. [The completed failure investigation](EXTERNAL_FAILURE_ANALYSIS.md) found reproducible scores and matching official preprocessing; neither the original-classifier spot check nor simple face cropping resolved the failure. A clean pretrained control, broader training domains and a new untouched external holdout remain necessary.

The pretrained adapter comparison completed on 1 November 2026 with 99.40% raw held-out accuracy on this OpenForensics subset. See [adapter results and limitations](ADAPTER_EXPERIMENT.md). A [frozen-policy external evaluation](EXTERNAL_EVALUATION.md) on a deterministic Swappir subset is now running; external results remain pending.

- Frozen local pretrained ViT encoder, residual bottleneck adapter, classification head and spatial localization head. A small from-scratch CNN is a control, not a pretrained CNN reproduction.
- Joint binary classification, mask BCE and soft Dice training. Fake samples without masks contribute only classification loss; real crops have empty masks. A run requires at least one annotated fake.
- Optional robust augmentation applied independently of class. All probe maps share fixed crop coordinates: JPEG 75, JPEG 50, half-size restoration, blur radius 0.7.
- Strict manifest checks for source leakage, known identity leakage and duplicate content. Checkpoints record training sources, identities, hashes, seed and backbone revision.
- Independent train, development, calibration and test partitions. Development predictions come from a detector that never trained on development data. Reliability is cross-fitted over connected source/identity groups within development, then fitted on all development groups. This is held-out detector inference plus OOF reliability, not an automated K-fold detector training system.
- Calibration-only Platt scaling and F1 threshold selection; calibration-only reliability acceptance threshold. With fewer than 20 accepted calibration samples, or no operating point whose Wilson upper error bound is <= 10%, all decisions abstain. This rule is experimental, not a statistical deployment guarantee under adaptive selection or domain shift.
- AUROC, average precision (step-integral PR area), F1, FPR/FNR, Brier, ten-bin ECE, per-class mask IoU/Dice, reliability Brier, source-cluster bootstrap interval for overall test error, and five matched-coverage selective-risk points. Ties use expected risk under random selection, avoiding row-order advantages.
- Ablations: base confidence, probe averaging, confidence + quality, adding score disagreement, adding map stability/concentration. Re-run with augmentation on/off and different backbones for training ablations. Compute is shared for feature ablations; these are not separate latency measurements for each method.
- App: expanded four-probe attribution stability and adjacent-sample face tracks. Box tracks can switch or fragment and are not biometric identity. Gaps and ambiguous associations start new tracks.

## Dataset contract

Create a CSV from `research-manifest.example.csv`. Paths resolve relative to the CSV. Images must already be aligned facial crops. Masks must be binary (0/255), registered to the crop and exactly the same dimensions. Do not pass full-scene masks with cropped images. Extraction does not redetect faces or prove the crop contains a face.

`source_id` must identify a connected original/source family: all frames, compressions and manipulated derivatives belong together. Face swaps involving two originals require grouping both source families together, not merely assigning each output a new ID. Namespace IDs consistently across datasets. `identity_id` accepts pipe-separated participating identities; leave it empty only when unknown and record that limitation. Unknown identities cannot be checked automatically. Use unique `dataset` and `method` values for reporting and holdouts.

Use fixed official FaceForensics++ train/test assignments where available; carve development and calibration out of the training/development pool by independent sources. Do not move published test sources into training. If official splits are not identity-disjoint, record a separate identity-disjoint protocol rather than claiming both. Reserve Celeb-DF v2 as external test. A dedicated licensed photograph test set and a modern-generator holdout are still required.

## Commands (PowerShell, project root)

```powershell
# Train the adapter and localization head from the installed local ViT.
.\.venv\Scripts\python.exe scripts/train_research.py data/research/manifest.csv --output models/research/adapter.pt --augment --epochs 10
# Optional GPU: use --device cuda after installing a compatible PyTorch build.
# CNN control: replace --backbone with cnn; default is vit_adapter.
# Unseen method experiment: add --exclude-method METHOD to training.

.\.venv\Scripts\python.exe scripts/extract_research.py data/research/manifest.csv --checkpoint models/research/adapter.pt --output data/research/features.json
.\.venv\Scripts\python.exe scripts/evaluate_research.py data/research/features.json --output data/research/results.json

# Tiny synthetic plumbing check; never use its metrics in a paper.
.\.venv\Scripts\python.exe scripts/smoke_research.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

Training uses a fixed epoch count and never reads test pixels for optimization. Manifest validation hashes files across all partitions to catch duplicates; hashing does not fit models. Extraction generates all held-out features, so keep test reports locked until model choices are frozen. Outputs and checkpoints are local and may contain private dataset paths. The runtime app does not load these experimental checkpoints automatically or train on uploaded media.

The installed ViT is already a deepfake classifier backbone with external training provenance; downstream split checks cannot establish that its original pretraining was uncontaminated. A paper needs a clean general-purpose pretrained backbone and reproducible conventional pretrained CNN control, plus a documented dataset-overlap audit. This implementation is not GenD or DeepfakeBench reproduction.

## Remaining empirical and engineering work

1. The directly accessible OpenForensics subset has been acquired and its crop/mask preprocessing audited; see `OPENFORENSICS_DATA.md`. Additional external datasets, dedicated photograph evaluation and modern-generator holdouts are still needed. FaceForensics++ and Celeb-DF access is no longer a prerequisite for starting the baseline experiments.
2. Compare the first trained CNN against pretrained controls, tune only on development, and freeze the protocol before external evaluation. Run multiple seeds and all holdout/robustness conditions, including combinations and video re-encoding.
3. Extend confidence intervals to paired matched-coverage comparisons, characterize sample-size sensitivity, and audit localization quality. The current interval is for overall test error only.
4. Evaluate temporal aggregation with the same research detector and localization probes. App box tracks are a starting point; the offline runner currently evaluates prepared images/frames, not complete video-level experiments.
5. Integrate a validated research checkpoint, localization overlays and validated acceptance policy into the upload application. Keep risk, estimated correctness and stability distinct. Until then the app remains the previous uncalibrated detector with attribution.
6. Add a defined opt-in migration/retention policy for saved history. Existing records are preserved and still require explicit deletion; original videos are removed after processing. Automated history expiry is not implemented in this change.
7. Complete the literature review and novelty audit. Publish negative results too if map stability adds no value beyond confidence/quality/disagreement.

Training saves an atomic checkpoint after each epoch. To resume, repeat the same command with `--resume`; the epoch count is the total target, and training configuration and manifest must match. Feature extraction also accepts `--resume` and saves progress every 100 rows, with checkpoint and manifest fingerprints checked before reuse.

The complete semester research plan is not finished. Initial dataset acquisition and CNN training are complete; pretrained comparisons, external experiments and paper conclusions remain outstanding.
