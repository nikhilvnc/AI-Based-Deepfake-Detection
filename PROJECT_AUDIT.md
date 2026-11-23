# VeriTrace project audit

Audit date: 1 November 2026. Scope: application, research/data preparation, persisted experiments, dependency/resource inventory and low-cost diagnostics. **No new detector training, downloads, deployment, threshold selection or baseline rewriting was performed.** The selected improvement implementation is pending the user's explicit approval gate.

## Architecture and data flow

```mermaid
flowchart LR
  A[React upload] --> B[FastAPI validation and CPU queue]
  B --> C[Image decode or bounded MP4 frame sampling]
  C --> D[Haar faces and 15 percent margin]
  D --> E[Original local ViT classifier]
  E --> F[Raw fake scores and Inconclusive verdict]
  E --> G[Occlusion, image Grad-CAM, optional probes]
  F --> H[SQLite history and PDF/JSON reports]
  G --> H
  I[Official archives and annotations] --> J[Prepared manifests and masks]
  J --> K[Offline detector training]
  K --> L[Development/calibration/test probe features]
  L --> M[Source calibration and reliability policies]
  M --> N[Frozen external evaluation]
```

The two branches are separate. `backend/detector.py` loads the pinned `dima806` ViT safetensors and official processor, not any research checkpoint. Its softmax index 1 means fake. `backend/main.py` returns `calibrated=False` and Inconclusive for scored inputs. `frontend/src/ResultSummary.jsx` does not invent Real/Fake decisions or confidence from raw scores. A research accuracy claim therefore does not establish current app accuracy.

### Application inventory

- `backend/media.py`: verifies decoded content, 10 MB/20 MP image limits, EXIF orientation and alpha-on-white composition; RGB PIL images; grayscale conversion only for detection/quality. Haar frontal detector uses minNeighbors 5, minSize 48, bounded detection resolution, 15% margin, largest faces first.
- `backend/video.py`: MP4 header/decoder validation, 50 MB, 30 s, Full HD, 120 FPS and 3,600-frame bounds. Sequential OpenCV BGR decoding is converted to RGB. Up to 16 uniformly spaced frames are classified; truncated/inconsistent streams fail explicitly.
- `backend/main.py`: one CPU worker and bounded queue; image score is maximum across up to four faces. Video score is mean of per-frame maxima over scored frames. No-face frames remain unscored. Box-IoU tracks are not biometric identities or a temporal detector.
- `backend/evidence.py`, `stability.py`, `tracking.py`: 4x4 occlusion attribution, image Grad-CAM, fixed JPEG/resize/blur probes, conservative adjacent-box tracking. These are not verified forgery boundaries or correctness estimates.
- `backend/history.py`, `reports.py`: transactional SQLite, derived previews/evidence, JSON/PDF export and deletion. Original video temporary files are deleted after processing. Saved history has no automatic retention expiry.
- `frontend/src`: React 19/Vite 6, same-origin API polling, image/video selection, results, evidence, history and reports. No research-checkpoint selection or calibration policy is wired into the UI. CSS and presentation components do not participate in model scoring.

### Research inventory

- `scripts/prepare_openforensics.py`: official Train stays train; Val source filenames deterministically partition dev/calibration; Test-Dev stays test. Quotas, crowd/tiny-face filtering and real-crop/fake-box overlap exclusion apply. Ground-truth boxes plus 15% margin are resized to at most 320 px and saved PNG. Fake polygons provide **face-region masks**, not exact changed-pixel truth.
- `scripts/prepare_swappir.py`: deterministic 500 target-real/SimSwap pairs, pinned archive revision, selected-member CRC verification, decoded SHA records; donor/target source and identity strings retained. Both classes are GPEN-enhanced; real means no face swap. All 1,000 images are already inspected exploratory test data.
- `research/protocol.py`: validates labels, required metadata, byte duplicates, source/known-identity split separation; constructs connected groups. OpenForensics identities are unknown. Filename IDs are not proof of distinct source content.
- `research/model.py`: small scratch CNN; frozen 12-layer ViT plus residual adapter; fully fine-tuned ImageNet ResNet18. Every branch produces one fake-class logit and a spatial mask logit. ResNet converts the shared [-1,1] tensor to ImageNet-normalized RGB. Crop-preserving 224 resize intentionally differs from torchvision's standard 256/center-crop recipe.
- `scripts/train_research.py`: Python/NumPy/Torch seed 42; AdamW lr 1e-4, default weight decay 0.01; no scheduler, early stopping, differential learning rates or gradient clipping. Classification BCE + known-mask BCE + soft Dice, each coefficient 1. Augmentation probability 0.5 selects one of JPEG75/JPEG50/half-size restoration/blur0.7, independent of class. Masks remain aligned because geometry is preserved.
- `scripts/extract_research.py`: original plus four probes, no face redetection. Saves probabilities, map response and quality features. `face_size` is input-crop minimum dimension, not measured face extent. No original logits or embeddings are retained by the baseline extractor.
- `scripts/evaluate_research.py`: source-calibration Platt-style logistic fit and F1 threshold; development-group cross-fitted correctness models; source-calibration acceptance threshold. `evaluate_external.py` loads those policies unchanged; no external fitting. Raw 0.5 and calibrated decisions remain distinct.
- `run_research_experiment.py` and `run_external_experiment.py`: staged workers, exclusive locks, atomic status/checkpoints, per-stage errors, protocol file checks. Resumption is epoch-boundary and 100-feature-row based; process restart after a crash needs stale-lock review.
- `compare_external_models.py`: identical SHA sets and metadata required, paired source/identity bootstrap of correctness differences. Existing models agree on every external binary decision; this does not imply identical scores or representations.

## Experiments and provenance

Source manifest: 5,969 train / 991 dev / 991 calibration / 2,000 test. SHA-256 `ddc38fd8100e9f4e04ac8e9fc438a54bc1b11bdeebc916effe6c0bb6d35f1e64`.

| Experiment | Initialization and optimization | CPU training time |
| --- | --- | ---: |
| CNN baseline | Scratch, 10 epochs, batch 32 | 11.09 min |
| ViT adapter | Frozen deepfake-pretrained encoder, 100,674 trainable parameters, 10 epochs, batch 8 | 465.30 min |
| ResNet18 | ImageNet-1K V1, all 11,177,538 parameters trainable, 10 epochs, batch 16 | 117.59 min |

The audit verified all eight frozen-file entries in existing protocols. Feature/result checkpoint IDs agree. New provenance records are under `output/research/generalization-audit-20261101/`. There is no `.git` checkout in this workspace; a new source-code hash inventory substitutes for an unavailable commit ID. Older runs did not record complete code fingerprints, so historical source reconstruction is incomplete. A matching model hash does not prove uncontaminated pretraining.

## Confirmed issues and limitations

1. **Composite-source extraction guard:** checkpoint overlap uses exact whole-string membership, unlike token-aware manifest validation. A checkpoint containing `a|b` does not reject evaluation source `b|c` if identities are unknown. A strict expected-failure test reproduces this. Current OpenForensics training IDs are single-valued; this is not evidence that this bug caused the measured collapse.
2. **Probability clipping:** calibrator reconstructs logits from probabilities clipped to [1e-6,1-1e-6]. It destroys tail ordering; 996/1,000 ViT external scores collapse at the lower clip. Save raw logits in a new schema before future calibration experiments. ResNet also fails without this collapse, so clipping is not the primary shared cause.
3. **Split independence is incomplete:** decoded-pixel audit has no duplicates, but visual review supports three dev/calibration near-duplicate scene pairs with distinct filename IDs. See root-cause report. Historical source scores remain reported, with stronger limitations; no old split was rewritten.
4. **Resume provenance gaps:** a manifest CSV hash does not cover changed image/mask bytes. Training configuration does not bind full asset hashes, code, device and all RNG states; CUDA RNG and NumPy continuation state are absent. Feature resume trusts matching final metadata without independently validating the complete finding set. Existing CPU reproducibility tests pass, but future content changes must fail closed.
5. **Loss/selection observability:** only joint training loss and augmented training accuracy are logged. No epoch-level development loss, separate loss terms, gradient norms or BN summaries. These cannot be reconstructed retrospectively as observed training curves.
6. **Reliability is not OOD detection:** there is no support-distance or domain-shift gate. Calibration success on a source mixture cannot establish external accepted-risk control. The adaptive Wilson rule also uses rows rather than independent clusters and searches multiple cutoffs; it is not a simultaneous guarantee.
7. **Dataset preparation differences:** tight PNG ground-truth crops versus enhanced 500x500 JPEG portraits, different scale/context and manipulation families. Export format is not directly supplied to the neural network; decoded processing footprints can still differ. Actual original JPEG quality cannot be recovered from prepared PNGs.

## Tests and resources

Current full suite: **72 passed, 1 expected failure**, 17.21 seconds. The expected failure is the newly documented composite-source rejection defect, not a fixed issue. Existing tests cover API errors, image safety, video decoding, attribution/Grad-CAM, history, masks, splits, model gradients, checkpoint round-trip, CPU resume, calibration isolation and paired comparison. New diagnostic tests cover RGB/scaling parity, fake-logit direction, undefined precision when no fakes are predicted, clipping-induced ranking loss and the overlap defect. An initial synthetic test used too-tight float tolerance; its tolerance was corrected to 1e-7 without changing preprocessing.

Hardware: Intel i5-13500H, 12 cores/16 logical processors, about 15.73 GiB visible RAM, about 5.50 GiB available at inventory, Intel Iris Xe integrated graphics. Installed Torch 2.6.0+cpu / torchvision 0.21.0+cpu; CUDA unavailable, no CUDA VRAM or GPU mixed precision. FP32 CPU is the supported baseline. `pip check` passed. Disk free was about 61.3 GB decimal; dataset files occupy 4,634,053,187 bytes of the 15 GB allowance. No new dataset was acquired.

Missing coverage: asset-content mutation on resume, token-normalized checkpoint overlap, model/probe/schema changes on final-feature reuse, GPU reproducibility, per-domain calibration/rejection, broader perceptual/identity audits, frontend end-to-end validation of future research integration, and multi-domain group-balanced sampling. These belong to the approval-gated implementation, not claims of completed fixes.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts/audit_generalization.py
.\.venv\Scripts\python.exe scripts/audit_model_behavior.py
.\.venv\Scripts\python.exe scripts/audit_near_duplicates.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

These scripts write only new audit outputs; models, manifests, old results and app inference remain unchanged. See `ROOT_CAUSE_ANALYSIS.md`, `GENERALIZATION_RESULTS.md` and the approval-gated `IMPROVEMENT_PLAN.md`.
