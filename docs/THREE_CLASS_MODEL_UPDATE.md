# Three-class engineering experiment — 29 November 2026

The user requested Real / Fake AI-Generated / Fake Deepfake classification on 28 November. This experiment is separate from the adopted binary journal study. It does not change its research questions, checkpoints, manifests, or historical results.

**Outcome: trained and evaluated, but not activated.** The candidate fails the predeclared deployment criteria. The existing application model, image/video behavior, and UI remain unchanged. Neither this candidate nor the existing screening system has demonstrated reliable three-class generalization on the evaluated sample.

## Data actually used

Google Images searches were performed for real photographs, synthetic faces, and facial deepfakes. Search thumbnails, diagrams and uncertain-origin results were not treated as verified labels. The collection therefore differs from the requested top-100-per-category web-image collection.

- Acquired 100 HiDF real photographs and 100 paired HiDF facial deepfakes, plus 100 Syn-Vis generated portraits, for training/development.
- Reserved 30 additional HiDF real/deepfake pairs and 30 StyleGAN3-generated images for testing.
- Integrated 100 existing real and 100 existing fake OpenForensics training crops, preserving the original training designation.
- Final split: 440 training, 60 development, 90 test images. All 590 decoded successfully and survived the configured duplicate checks.

Labels follow publisher provenance, archive membership and generation documentation. They are not model-generated labels or independent forensic proofs. SHA256 checks cover source bytes and decoded pixels; cross-split difference-hash checks use distance <=4 and quarantine full groups on a conflict. No duplicates were flagged. This is not exhaustive semantic duplicate detection.

HiDF source/donor identifiers are disjoint across the new splits and exclude the earlier inspected HiDF subset. Unknown cross-dataset identities and pretraining overlap remain unresolved. All classes use EXIF orientation, RGB conversion, bilinear resizing to 224×224 and PNG output. Existing OpenForensics inputs were already facial crops; this source difference remains a limitation.

## Executed training and results

Trained a new three-class linear head on the existing frozen SigLIP encoder. Used training-only feature normalization, class-weighted cross entropy, AdamW, learning rate 0.01, weight decay 0.001, 100 epochs and seed 42. Development macro F1 selected epoch 35; development loss broke ties. This is classifier-head retraining, not full-backbone fine-tuning.

Both systems were evaluated on prepared 224×224 images. The baseline retains the app's facial detection and four score probes, omitting optional heatmaps. This is not a full-resolution upload benchmark. Ambiguous or inconclusive baseline outputs are unclassified and count as incorrect in all-sample three-class accuracy.

| Reserved test: 90 images | Accuracy | Macro precision | Macro recall | Macro F1 | Classified coverage |
|---|---:|---:|---:|---:|---:|
| Existing application screening policy | 10.00% | 39.53% | 10.00% | 9.46% | 61.11% |
| Existing channels, forced-choice diagnostic rule | 6.67% | 16.55% | 6.67% | 7.52% | 100% |
| New three-class candidate | 34.44% | 25.00% | 34.44% | 28.88% | 100% |

Candidate development accuracy was 80.00%, macro F1 79.75%. Candidate reserved-test recalls were Real 40.00%, AI-Generated **0.00%**, and Deepfake 63.33%, with 30 images per class. The large development-to-test drop demonstrates failure on this test; it does not establish a specific causal explanation such as memorization.

The numerical deployment rule required development and test macro F1 >=80%, every class recall >=70%, and at least three percentage points of accuracy improvement over the deployed-policy comparator. Both development and test gates failed. An additional independent real/deepfake-domain verification was also required. No candidate checkpoint was copied into the deployed model directory or wired into the UI.

The reserved real/deepfake images share the training publisher. The synthetic generator changes from Qwen-derived Syn-Vis to StyleGAN3. This is not an independent-domain test for all three classes and is not the requested unseen Google Images benchmark. These test images are now inspected and must not be reused as a fresh holdout after further tuning.

## Artifacts and verification

Full local report: `output/three-class-20261128/report.md`.

The same directory contains `protocol.json`, `implementation-freeze.json`, `manifest.json`, `audit.json`, `features.pt`, `training-history.json`, `candidate.pt`, `evaluation-freeze.json`, `baseline-cache.json`, `results.json`, `verification.json`, and a training-only preview. Data and models remain excluded from Git by the existing project rules.

Candidate SHA256: `1628c246517925e76dbe8cd269bf2c3fe2ed429e5cc9d76fc0b18167c38e23d8`.

The independent verifier checked all 150 development/test prediction records, six metric tables, confusion matrices, accuracy, precision, recall, F1, coverage and frozen artifact hashes. There were no baseline scoring errors. The application test suite passed 180 tests; the subsequently added interrupted-download retry test also passed. The initial broad test command accidentally collected third-party library tests; restricting discovery to `tests` and using a short workspace temporary path resolved collection and Windows path-length issues without changing journal code.

New commands:

```powershell
.venv/Scripts/python.exe scripts/prepare_three_class.py
.venv/Scripts/python.exe scripts/train_three_class.py
.venv/Scripts/python.exe scripts/verify_three_class.py
.venv/Scripts/python.exe scripts/report_three_class.py
```

Acquisition and training refuse to overwrite completed artifacts. Preserve this experiment and its frozen code when creating a new version. Verification and report generation may be rerun against the existing results.

## Sources and next requirement

- [HiDF — Kang, Jeong and Lee](https://zenodo.org/records/16140829): CC-BY-NC-4.0, noncommercial research.
- [Syn-Vis-v0 — Reto Wyss](https://huggingface.co/datasets/retowyss/Syn-Vis-v0): individual images CC0; compilation/documentation CC-BY-SA-4.0. Pinned revision `100262732989e77f38cd831d70a376a93735006a`. Retain attribution/share-alike terms for derived curation where applicable.
- [StyleGAN3 images — Mohammad Hafezi](https://zenodo.org/records/18177207): author README explicitly identifies academic research and benchmarking as intended uses; no standardized license listed. No commercial permission inferred.
- [OpenForensics — Le et al., ICCV 2021](https://zenodo.org/records/5528418): CC-BY-4.0.

A reliable upgrade still needs broader, verifiably labeled generator and manipulation coverage, development-only model selection, and a newly reserved independently sourced test. The inspected StyleGAN3 test must not become a tuning target while retaining an “unseen” claim. The failed candidate is evidence for what this small experiment could not achieve, not a journal accuracy improvement or a deployment-ready model.
