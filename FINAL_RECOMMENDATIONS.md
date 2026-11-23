# Recommendations at the approval gate

1 November 2026. This is the completed audit/diagnosis recommendation, **not a claim that a new improved detector has been trained**.

## What is established

- Both the ViT adapter and general-purpose ImageNet ResNet18 achieve high source accuracy and chance-level ranking on the inspected Swappir subset; all fake images are missed. A backbone swap alone did not help.
- Pipeline checks, fresh inference, official normalization tests and decoded-image checks do not support label reversal or corrupted input as the explanation. Probability clipping changes ViT ranks, but the ResNet raw failure exists without that problem.
- Source-only reliability accepts shifted mistakes. Stable scores and missing maps are not evidence of authenticity, and source calibration does not solve poor ranking.
- The audit discovered a composite-source checkpoint guard defect and three visually supported near-duplicate dev/calibration pairs missed by filename grouping. They require corrective protocol work. The guard defect was not shown to affect these existing single-source training runs; the pairs do not account for the whole external collapse.
- Input/context/processing measurements and a small embedding diagnostic support a substantial shift and loss of external class separation. Exact causal contributions of generator type, enhancement, preprocessing history, localization supervision and dataset shortcuts remain unresolved.

## What changed in this audit

Added isolated diagnostic scripts (`audit_generalization.py`, `audit_model_behavior.py`, `audit_near_duplicates.py`), focused tests, frozen-file/code inventories, metrics/reliability diagrams, domain profiles, perceptual candidate screening and five requested reports. No detector, app, dataset split, checkpoint or baseline result was replaced. The composite-source issue is recorded as a strict expected-failure test until the implementation is approved. Full regression result: **72 passed, 1 expected failure**, with the existing upstream deprecation warning.

The full 10,951-image decode/profile audit, fixed 64-image ResNet five-view diagnostic and new candidate screen are complete. These are inference/audit activities, not improved-model training. Historical ViT processor/reinference/original-classifier/crop checks were reused rather than unnecessarily repeated.

## What helped and what failed

No training improvement has demonstrated credible external benefit. Scratch CNN was weak even within-source; pretrained adapter/ResNet improved source classification but both failed externally. Frozen calibration, current probes, simple cropping and backbone replacement did not fix the measured failure. Diagnostic engineering helped establish scope and expose safeguards, not accuracy gains.

The strongest substantive next strategy is controlled broader-domain training with balanced labels inside each domain and connected-source separation. First run the smaller, explicitly specified augmentation pilot after repairing measurement/split safeguards; it tests one bounded hypothesis without downloads or an architecture replacement. If the pilot fails, retain the negative result and prioritize data-domain coverage rather than increasing epochs or tuning Swappir thresholds.

## Integration decision

**Do not integrate either research checkpoint as a reliable authenticity detector.** Keep the app's current Inconclusive semantics and attribution limitations. Passing code tests and source accuracy are not evidence for deployment. A future acceptance policy needs diverse development data, independent calibration, coverage/error reporting, domain-shift evaluation and an untouched final external test. The final test has not been secured, and no new-dataset independence or pretraining-contamination-free claim is justified.

## Approval needed now

The attached user request explicitly says “After approval, implement and test the selected approach” and “Obtain approval before substantial downloads or long training runs.” Accordingly, the concrete next action is the safeguards plus two-arm pilot in [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md): **45–90 minutes estimated, maximum 1 GB extra outputs, no downloads, two sequential ResNet18 arms, three epochs each, at most 2,000 training crops, no external tuning.** Nothing expensive has been started under this proposal.

Broader datasets, new architectures, multiple seeds and a final external test are separate stages, not silently included in that approval. Improved-model results remain **not run / pending approval** in `GENERALIZATION_RESULTS.md`.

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
