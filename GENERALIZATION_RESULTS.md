# Generalization results — audit stage

Completed measurements as of 1 November 2026. No new improved model has been trained under the audit request. Existing tests are already inspected; all cross-model comparisons here are exploratory.

## Detection and class-specific behavior

All sets are balanced by class, so accuracy equals balanced accuracy. Fake is the positive class. Precision is unavailable when no fake predictions exist. PR area means step-integral average precision (AP).

| Model/domain | Policy | Accuracy / balanced | Fake precision | Fake recall | Fake F1 | Real specificity | AUROC | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN-source | raw | 0.5810 | 0.6311 | 0.3900 | 0.4821 | 0.7720 | 0.6146 | 0.6115 |
| CNN-source | calibrated | 0.4985 | 0.4992 | 0.9910 | 0.6640 | 0.0060 | 0.6146 | 0.6115 |
| ViT-source | raw | 0.9940 | 0.9950 | 0.9930 | 0.9940 | 0.9950 | 0.9992 | 0.9994 |
| ViT-source | calibrated | 0.9935 | 0.9950 | 0.9920 | 0.9935 | 0.9950 | 0.9991 | 0.9992 |
| ResNet-source | raw | 0.9905 | 0.9833 | 0.9980 | 0.9906 | 0.9830 | 0.9996 | 0.9997 |
| ResNet-source | calibrated | 0.9925 | 0.9930 | 0.9920 | 0.9925 | 0.9930 | 0.9996 | 0.9997 |
| ViT-external | raw | 0.5000 | N/A | 0.0000 | 0.0000 | 1.0000 | 0.4627 | 0.4832 |
| ViT-external | calibrated | 0.5000 | N/A | 0.0000 | 0.0000 | 1.0000 | 0.5020 | 0.5025 |
| ResNet-external | raw | 0.5000 | N/A | 0.0000 | 0.0000 | 1.0000 | 0.4878 | 0.4934 |
| ResNet-external | calibrated | 0.5000 | N/A | 0.0000 | 0.0000 | 1.0000 | 0.4878 | 0.4934 |

Improved-model rows: **not run; pending approval**. Original live-app ViT has only the earlier 32-image external spot check in this investigation (50%, all real); do not confuse that with the fully evaluated research ViT adapter.

## Confusion matrices, calibration and uncertainty

Confusion order is TP / FP / TN / FN. Accuracy intervals use 500 bootstrap resamples of connected source/identity groups, seed 42. They describe observed clusters; they do not incorporate unknown identity relationships, model-selection reuse or population/domain uncertainty.

| Model/domain | Policy | TP / FP / TN / FN | FPR | FNR | Brier | ECE | Accuracy 95% interval |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| CNN-source | raw | 390 / 228 / 772 / 610 | 0.2280 | 0.6100 | 0.2452 | 0.0635 | 0.5582–0.6045 |
| CNN-source | calibrated | 991 / 994 / 6 / 9 | 0.9940 | 0.0090 | 0.2418 | 0.0358 | 0.4763–0.5199 |
| ViT-source | raw | 993 / 5 / 995 / 7 | 0.0050 | 0.0070 | 0.0057 | 0.0043 | 0.9901–0.9973 |
| ViT-source | calibrated | 992 / 5 / 995 / 8 | 0.0050 | 0.0080 | 0.0111 | 0.0618 | 0.9895–0.9970 |
| ResNet-source | raw | 998 / 17 / 983 / 2 | 0.0170 | 0.0020 | 0.0085 | 0.0097 | 0.9856–0.9955 |
| ResNet-source | calibrated | 992 / 7 / 993 / 8 | 0.0070 | 0.0080 | 0.0110 | 0.0611 | 0.9881–0.9965 |
| ViT-external | raw | 0 / 0 / 500 / 500 | 0.0000 | 1.0000 | 0.4999 | 0.4999 | 0.5000–0.5000 |
| ViT-external | calibrated | 0 / 0 / 500 / 500 | 0.0000 | 1.0000 | 0.4556 | 0.4538 | 0.5000–0.5000 |
| ResNet-external | raw | 0 / 0 / 500 / 500 | 0.0000 | 1.0000 | 0.4989 | 0.4989 | 0.5000–0.5000 |
| ResNet-external | calibrated | 0 / 0 / 500 / 500 | 0.0000 | 1.0000 | 0.4539 | 0.4509 | 0.5000–0.5000 |

Real-class precision/F1, sensitivity/specificity bootstrap intervals, probability quantiles, histogram counts and reliability bin counts are in [metrics.json](output/research/generalization-audit-20261101/metrics.json). AUROC/AP confidence intervals were not computed in this audit; no significance claim is based on their small differences.

![Fake-probability reliability diagrams](output/research/generalization-audit-20261101/reliability-diagrams.svg)

The diagrams compare mean predicted fake probability with observed fake frequency, not probability of correctness. The diagonal is ideal calibration; empty bins are omitted. ECE depends on the ten fixed bins.

## Selective prediction and paired external comparison

| Model | External accepted | Coverage | Error among accepted | Frozen reliability threshold |
| --- | ---: | ---: | ---: | ---: |
| ViT adapter | 1000 | 100.00% | 50.00% | 0.016055 |
| ResNet18 | 1000 | 100.00% | 50.00% | 0.309080 |

Both make identical binary decisions at raw threshold 0.5 on the same 1,000 samples. Paired accuracy difference is 0, clustered interval [0,0], across 223 connected groups. This degeneracy follows from identical correctness vectors, not proof that the model score functions or future performance are equivalent. The external accuracy interval [0.5,0.5] also follows from balanced real/fake source pairs with all-real predictions.

## Training cost and observed history

| Model | Epochs | CPU minutes | Last joint loss | Last augmented training accuracy |
| --- | ---: | ---: | ---: | ---: |
| CNN | 10 | 11.09 | 1.8403 | 61.74% |
| ViT adapter | 10 | 465.30 | 0.1870 | 99.66% |
| ResNet18 | 10 | 117.59 | 0.0792 | 99.88% |

No epoch-level development curves or separate classification/mask/Dice loss histories were logged. They are unavailable rather than inferred from total loss. New pilot timing is an estimate, not a completed result.

## Controlled diagnostic results

- Full prepared-image audit: 10,951 decodes, no exact decoded-pixel duplicates. Perceptual candidate review supports three development/calibration scene-near-duplicate pairs; no train/test near-duplicate was visually confirmed in this limited screen.
- ResNet diagnostic: first 16 real/16 fake source-dev and external rows, five views. Source accuracy 96.875% and fake recall 100% under each view; external accuracy 50% and fake recall 0% under each view. These 64 examples do not replace the full benchmark.
- Existing ViT reinference: max saved-score difference 2.69e-7; official preprocessing difference zero. Existing external face-crop check remains 50%.
- All eight frozen protocol file checks passed. Three trained checkpoints were additionally matched to result hashes while building this report.
- Regression suite: 72 passed and 1 strict expected failure documenting the source-token guard defect. No selected improvement has been implemented or trained yet.

## Important limits

One seed per baseline; narrow selected domains; same-source unknown identities; observed dev/cal near duplicates; inspected test sets; coarse face masks; no full video-level research validation; unknown original ViT pretraining overlap; no full ImageNet overlap audit. No new untouched final external set is available. See [ROOT_CAUSE_ANALYSIS.md](ROOT_CAUSE_ANALYSIS.md) for evidence classifications and [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) for the approval-gated experiment.

## Approved pilot implementation — 2026-11-02

The user approved the safeguards and two-arm pilot. Implementation and validation are complete (80 tests passed; real-ResNet resume and batch-16 smoke passed). The bounded background worker has been launched. Results remain pending until evaluation completes. The current protocol, live status and logs are under `output/research/augmentation-pilot-v2-20261102/`; see `docs/AUGMENTATION_PILOT.md`. Earlier pending-approval statements describe the original audit stage and are superseded by this update. No application detector was replaced and no improvement claim is yet supported.

## Completed augmentation pilot — 2 November 2026

The two-arm pilot completed in 47.7 minutes with 276 MB outputs. Corrupted-development balanced accuracy: fixed probes 98.375%, mild randomized augmentation 96.125%. Both arms achieved 50% raw/calibrated external accuracy and 0% fake recall. Mild augmentation failed the predeclared criteria. See output/research/augmentation-pilot-v2-20261102/report.md. This supersedes the earlier pending-results update.

The subsequent user request authorized proceeding with an efficient remedy. Domain-balanced frozen-encoder adaptation is implemented with donor/target component separation, no downloads, a fixed classifier fit and an explicit source-only control. All results from repurposed Swappir remain exploratory. See docs/MULTIDOMAIN_TRANSFER.md and output/research/multidomain-transfer-20261102/.

## Domain adaptation implementation — 2 November 2026

A fixed-encoder domain-balanced classifier completed in 116 seconds. Reserved Swappir identity groups improved from 50% accuracy / 0% fake recall / .5426 AUROC (matched source-only fit) to 64% / 52% / .7122. Source development accuracy was 95.5%. This failed the fixed acceptance criteria; it is evidence of partial learnability, not a reliable detector. Full metrics: output/research/multidomain-transfer-20261102/report.md.

A bounded end-to-end domain-balanced run was then launched under the user's instruction to proceed: approximately 600 crops per domain, equal real/fake representation, three epochs, existing ImageNet initialization, fixed threshold, preserved Swappir identity partitions, 45-minute cap and 500 MB output budget. Status/results: output/research/balanced-finetune-20261102/. Existing inspected Swappir is exploratory and independent validation remains required. No application integration is justified by the linear result.

## Completed balanced end-to-end adaptation — 2 November 2026

The fixed three-epoch run completed in 421.7 seconds, with approximately 135 MB outputs. All predeclared exploratory criteria were met. OpenForensics development: 95% accuracy, .9954 AUROC, 97% fake recall. Swappir development: 83.5% accuracy, .9101 AUROC, 76% fake recall. Reserved Swappir identity groups (200 crops): 79.5% accuracy, .9263 AUROC, 64% fake recall, using fixed threshold .5. Cluster bootstrap accuracy interval: approximately 75.0%–84.4%, conditional on the observed groups. Known training/held-out identity and exact-image overlap checks passed; the saved checkpoint contains all three epochs.

This is a useful improvement within the two represented domains, not independent cross-dataset validation: inspected Swappir was explicitly repurposed into training and reserved identity partitions. Scores must not be described as beating the old 50% benchmark on an unchanged untouched test. Unknown-generator capability and deployment reliability remain unproven. Preserve this checkpoint as the strongest current research candidate; next secure an untouched, separately sourced manipulation evaluation and calibrate confidence on representative development/calibration data. Application integration remains pending that evidence.

Results: output/research/balanced-finetune-20261102/report.md. Checkpoint and overlap evidence: output/research/balanced-finetune-20261102/verification.json. Earlier running/pending statements are superseded by this completion record.

## Prospective unseen-method evaluation launched — 2 November 2026

The next evaluation is frozen on 100 real/fake GPEN LFW Roop pairs from the official Swappir repository, excluding every known identity in all previously inspected Swappir crops and preventing identity reuse between selected pairs. Selected-member acquisition is running with a 100 MB image limit, combined 15 GB dataset cap, fixed balanced checkpoint and threshold .5. It automatically verifies files and evaluates after acquisition. Full regression: 83 passed, one upstream warning. Live state: output/research/unseen-roop-20261102/status.json. See docs/UNSEEN_METHOD_VALIDATION.md.

This measures unseen manipulation transfer within the same publisher/processing family. It does not satisfy fully independent dataset validation and is not a deployment approval. Results are pending acquisition; no metric is inferred from the prior 79.5% result.

## Completed unseen-method evaluation — 2 November 2026

The frozen balanced checkpoint failed the new Roop test: accuracy 49.5%, AUROC .5041, fake recall 5%, real recall 94%, on 100 real/fake pairs forming 100 known-identity groups. Clustered accuracy interval approximately 47.24%–51.5%. All known identities across previously inspected Swappir images and exact stored/original image bytes were excluded. No threshold or weights were adjusted. This is direct evidence that the 79.5% held-out-identity result within SimSwap does not establish unseen-method transfer.

Acquisition completed all 100 pairs but exceeded the original 30-minute acquisition/evaluation deadline. Under the user's continuation request, a separate offline completion verified the original sample selection, code fingerprint, checkpoint fingerprint and overlap checks, then scored cached images with an additional five-minute evaluation budget and no downloads. The original failure is retained in offline-completion.json. Selected image storage was approximately 12.6 MB. See output/research/unseen-roop-20261102/report.md.

Do not integrate this checkpoint as a general authenticity detector. The next substantive training intervention requires multiple manipulation methods with balanced real/fake processing, plus an untouched third-method or separate-dataset evaluation. Roop is now inspected: using any of it for training would require retiring this report as a final holdout and obtaining a new independent evaluation. Source identities and pretraining overlap remain partially unknown. Further threshold or confidence tuning cannot repair this near-chance ranking.

## Multi-method training and independent validation launched — 2 November 2026

The user authorized proceeding after the Roop failure. The new isolated run trains fresh ImageNet ResNet18 for three fixed epochs on OpenForensics, SimSwap and Roop. All six domain/class cells receive equal epoch exposure (1,800 samples per epoch, oversampling the smaller Roop cells). Roop has 60 unique training crops per class, so oversampling does not expand unique manipulation diversity. The previous Roop test is explicitly retired as a final holdout.

Before training, 50 HiDF real/fake pairs were reserved from the official publisher metadata and archive directories, approximately 18 MB selected raw images. HiDF is separate-publisher commercial-tool data with unknown exact generator IDs and unresolved cross-dataset identity/pretraining overlap. Fixed face cropping, explicit unsupported coverage, threshold .5 and success criteria are frozen before scoring. No HiDF images enter training or tuning.

The worker is confirmed training and will automatically acquire/evaluate HiDF afterward. Limits: one hour total, 500 MB research outputs, 100 MB selected image acquisition, 15 GB combined datasets. Tests: 87 passed, one upstream warning. Status and future report: output/research/multimethod-20261102/. Protocol and limitations: docs/MULTIMETHOD_TRAINING.md. Results are pending; this is not a deployment acceptance.
