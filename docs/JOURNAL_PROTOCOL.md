# Facial deepfake degradation study — protocol v1

Date: 3 November 2026. Status: **development specification; final run not frozen**. No journal selected. Governing scope: [JOURNAL_SCOPE_REVIEW.md](JOURNAL_SCOPE_REVIEW.md). Literature rationale and access limits: [JOURNAL_RELATED_WORK.md](JOURNAL_RELATED_WORK.md). Machine-readable choices: [journal_protocol_v1.json](../research/configs/journal_protocol_v1.json).

The design below makes the next implementation concrete. It is not a preregistration or a completed experiment. A final run needs audited manifests, acquired/verified weights, selected checkpoints and thresholds, a fresh holdout with permitted access, and hashed executable code. Missing bindings must not be filled with invented provenance.

## Questions and primary comparisons

- RQ1: How do selected detector configurations compare on source and external facial-manipulation images?
- RQ2: How do the same images' ranking and fixed-threshold outcomes change under JPEG compression, resizing and blur? How do those changes differ descriptively across domains?
- RQ3 is excluded from the first main run for efficiency. Preserve the prior augmentation pilot as historical evidence. A matched augmentation extension requires its own prospective specification; do not add it after seeing final-test results and call it confirmatory.

Primary ranking endpoint: AUROC of actual fake-class logits (or fake minus real logit for two-output models). Primary degradation contrasts, chosen before new inference: JPEG quality 50, resize 50%, and blur radius 1.0, each minus baseline within each configuration/domain. The remaining eight degraded conditions support severity curves and descriptive analysis; baseline supplies the reference. All baseline cross-configuration differences are reported; no best external model is selected for deployment.

For multiple primary intervals, provide both 95% pointwise intervals and conservative Bonferroni percentile intervals using the complete frozen family size (three contrasts times main configurations times evaluation domains). Label all other tests exploratory. Do not infer significance from overlapping/non-overlapping separate AUROC intervals. No population-wide guarantee follows from bootstrap intervals on a convenience sample.

## Main model configurations

Use general-purpose ImageNet-1K initialized **ResNet18** and **ViT-B/16**, with the encoders frozen and in evaluation mode. Extract ResNet global-average-pooled features and ViT's final class token. Train a linear binary classification head with BCE-with-logits only. No localization supervision, metric-learning loss, joint reliability model or classifier fusion is included.

Use torchvision's explicit `ResNet18_Weights.IMAGENET1K_V1` and `ViT_B_16_Weights.IMAGENET1K_V1` identifiers, never the mutable DEFAULT alias. Official acquisition URLs, full weight hashes, library versions and normalization are bound in the completed source stage. Both initial weights and frozen-feature paths are now available. The existing deepfake-pretrained ViT is not substituted for this model.

This is a comparison of frozen-feature detector configurations, not fully fine-tuned CNN versus Transformer capacity. It trades expensive encoder training for a small reproducible CPU workload. It does not reproduce any published specialist detector. The two legacy jointly supervised checkpoints may be reported in a separate exploratory appendix, with their different pretraining, losses and one-seed history stated. A published specialist baseline is deferred from v1 pending a documented resource/provenance check; do not claim state-of-the-art coverage.

Main fitting plan: cache features from the audited source train/dev/calibration samples once per encoder. Fit heads for seeds 17, 42 and 73. Two learning-rate candidates, 0.001 and 0.003; AdamW, weight decay 0.01, batch size 64, 30 epochs per candidate, no augmentation. Shuffle source training rows deterministically per seed/epoch; use inverse class-frequency BCE sample weights normalized to mean one on the training split. Use the same candidate budget for both configurations.

Choose the learning rate per configuration by mean baseline source-development raw-logit AUROC across the three seeds; ties choose the smaller rate. Use the final epoch, not a test-selected epoch. Fit thresholds separately per chosen seed using baseline source-calibration data. Keep all selected seeds in the final report; averaging scores is not the primary analysis. These seeds estimate head-fitting variability, not variability in pretrained encoder training.

## Data roles and eligibility

Source: use the existing prepared OpenForensics pool, retaining its recorded split roles and applying a consistent connected-family duplicate quarantine to a new main-study manifest. The source test has been inspected historically and must be labeled reused source evaluation. Do not relabel its origin as an official publisher split: verify the original preparation record. Require both classes in every fitting/evaluation partition.

Exploratory external: the already inspected GPEN LFW/SimSwap subset of Swappir. Roop and HiDF can be supplementary, explicitly inspected. None is a fresh final holdout. Real means no labeled facial forgery; GPEN may have processed both classes. Existing failures are not grounds for excluding a dataset or reversing score polarity.

Fresh external: reserve an independently sourced facial-manipulation holdout with known label definitions, access rights, selection procedure and source grouping before scoring. No final dataset is bound in v1; do not silently use an uninspected slice of a previously tuned dataset as independent confirmation. Preserve official split restrictions. If access or independent-group counts are insufficient, report the limitation or revise the design before final inference.

Use fixed supplied/audited face boxes for each baseline image. Fix any detector-assisted crop selection before degradations and log crop failures by class. Do not redetect faces after processing in the main study. Unknown identities remain unknown; filenames and perceptual similarity are not identity verification. Group all original/derived images and connected donor/target identities globally. Do not split connected groups to meet an image-count target.

Sample-size planning: target approximately 0.05 half-width for important class-rate intervals as a planning objective, not a promised precision. Under an independent Bernoulli worst-case approximation, 385 independent observations per class gives about this precision; correlated crops do not satisfy that assumption. Before final selection, estimate paired-AUROC interval precision by group resampling of development/exploratory data at feasible group counts. Record group sizes, class coverage, assumptions and the chosen fixed budget. Stop based on the predeclared sample list, never on favorable final confidence intervals. Exact final counts are unresolved until this calculation and holdout inventory exist.

## Deterministic processing grid

Decode RGB and apply stored orientation handling/crop coordinates first. Bilinearly resize the fixed crop to a common 224 × 224 RGB canvas, without center cropping. Call this the **baseline input**, not pristine camera media. Apply one condition to that canvas, then model-specific channel normalization. Both encoders receive identical geometry; official center-crop inference is intentionally not reproduced.

| Conditions | Exact definition |
| --- | --- |
| baseline | RGB 224 × 224 canvas, no additional degradation |
| jpeg_90, jpeg_70, jpeg_50, jpeg_30 | Pillow JPEG encode/decode at the named quality; subsampling=2 (4:2:0), optimize=False, progressive=False |
| resize_75, resize_50, resize_25 | Bilinear downsample to 168, 112 or 56 square pixels, then bilinear restore to 224 |
| blur_05, blur_10, blur_20 | Pillow GaussianBlur radius 0.5, 1.0 or 2.0 pixels on the 224 canvas; no unstated OpenCV sigma/kernel substitution |
| resize_50_jpeg_50 | Downsample to 112, restore to 224, then JPEG quality 50 using the same codec settings |

There are 12 conditions total. Every condition starts from baseline except the explicitly ordered combination. Use the same recipes for both classes. Store condition IDs and specification hashes; record Pillow and JPEG codec versions. Simulated transforms do not replicate a social platform's complete pipeline. Do not save 12 independent dataset copies or count them as additional independent images.

## Metrics, failures and uncertainty

Primary AUROC and AP use raw logits, preserving score ties. AP is step-integral average precision; record scored fake prevalence. Select a single baseline source-calibration threshold per configuration/seed by maximum balanced accuracy, then lower FPR, then distance to zero logit, then higher threshold as deterministic tie-breakers. Apply it unchanged across every processing condition and domain. Calibration here identifies the data partition used for threshold selection; no probability calibration or claimed calibrated confidence is included.

Report AUROC, AP, balanced accuracy, real/fake recalls, FPR, TP/FP/TN/FN, scored counts, total eligible counts and failures by class. Missing predictions are explicit failures, never zero logits or correct real predictions. Report absolute metrics on available cases and paired differences on the common scored subset, with the paired class coverage. Do not compare available-case deltas as if sample composition were fixed.

Each prediction record is identified by configuration, seed, dataset/domain, baseline sample ID, connected group ID and condition. Include raw logit or an explicit failure, baseline asset hash, crop record and frozen-run hash. Check sample IDs and metadata before pairing; reject duplicates, label/group conflicts and missing condition records.

Bootstrap connected source/identity groups with replacement (2,000 draws, seed 20261103), carrying all paired conditions together. Repeat the same group draws across training seeds, compute a delta per seed, and report the mean delta's group-bootstrap interval conditional on those fitted models. Separately report individual-seed values and their standard deviation. Do not pool seed predictions as independent samples or call the group interval full training uncertainty. Record invalid one-class resamples; suppress intervals when fewer than 95% of requested resamples are valid or fewer than two groups remain.

For external-minus-source degradation contrasts, resample domains separately only after checking that their known groups do not overlap. Unknown overlap must be disclosed. Otherwise resample the global connected components jointly. Interpret contrasts as descriptive because domains differ in content, forgery methods, annotation and preparation. Do not attribute them solely to dataset shift or restoration.

## CPU efficiency and resource envelope

Record CPU model, logical cores, RAM, OS, Python/PyTorch/torchvision/Pillow versions. Use CPU float32, four intra-op threads, one inter-op thread and sequential jobs. For latency, use 10 warm-up and 100 timed repetitions at batch size one, then a separate batch-16 throughput measurement if memory permits. Use a fixed development batch; report median and p95. Record loaded-model inference and decode/transform/normalization plus inference separately. Loading time is separate. Grad-CAM/probe overhead is supplementary, never included silently in score-only timing.

Proposed bounded execution: existing total dataset cap 15,000,000,000 bytes; at most 2 GB new model/cache artifacts and 1 GB new reports/predictions for this stage. First measure one encoder batch and project runtime. Use a six-hour feature-extraction cap and two-hour final-inference cap as stop-and-report limits, not runtime promises. A budget interruption produces an incomplete run, not a truncated result labeled complete. Record any revised caps or sample plan before final inference. No long experiment is launched by merely creating this specification.

## Freeze and outputs

Before fresh holdout scoring, bind source/audit/calibration/holdout manifests and asset hashes; connected-group precision plan; exact weights/preprocessing; selected head files and thresholds; condition grid; seed list; primary family; code/environment hashes; hardware/timing settings; sample-selection and stopping rules. Keep final outputs append-only in a new run directory. Resume only if frozen inputs match. Failed checks stop the run. Amendments after inspection are separate exploratory analyses.

Required outputs: dataset-role/group table, provenance table, baseline source/external metrics, per-domain severity curves, three primary paired contrasts with intervals, class-specific failure/coverage tables, seed variation, CPU latency/throughput, deviation log and allowed per-sample predictions. Grad-CAM and app screenshots are optional system context.

## Remaining bindings and current implementation

**Completed — 4 November 2026:** The final run completed within its inference cap, and an independent audit reproduced all 144 absolute metric tables and 12 primary paired intervals. [The results review](JOURNAL_RESULTS_REVIEW.md) and generated figures now provide the measured RQ1/RQ2 evidence. The external set is now inspected. Subsequent tuning would require a new independent holdout for fresh evaluation claims; no model or threshold was changed from this run.

**Update — 4 November 2026:** The [final evaluation specification](JOURNAL_FINAL_EVALUATION.md) now closes the open-data, audit, timing, statistics and runner choices. Its separate executable freeze controls the new run, `output/research/journal-final-v1-20261104`. Read that run's `status.json` for actual completion. The paragraphs below are historical stage records; original disabled configuration files and development freezes remain preserved.

Unresolved: ITT 2025 full-text comparison and journal fit; authorized independent holdout acquisition and media audit; full evaluation runner and controlled timing. The audited source manifest and general-purpose ViT weights are now bound in the configuration. Source feature extraction and main head fitting completed under a separate development freeze; consult [the source-stage results](JOURNAL_SOURCE_STAGE.md). The final evaluation `status` remains `development_specification`, not `frozen`.

Subsequent [precision and holdout planning](JOURNAL_PRECISION_AND_HOLDOUT.md) closes the development-based precision calculation and prospective reused-source selection: 512 known source groups, all 1,106 member crops. The preferred fresh candidate is the official FaceForensics++ Deepfakes/c23 public test partition, conditional on authorized access and media/group/crop audit. The initial primary family is 12 comparisons across source and this one external domain; historical external datasets remain exploratory. The small development-based extrapolation does not guarantee external precision. The preserved v1 JSON/source freeze is not rewritten; the separate prospective sample-plan artifact records these later choices. Media acquisition, actual external sample binding, the complete runner and final freeze remain pending.

Implemented with this specification: deterministic grid, logit ranking/operating-point helpers and per-seed paired group-bootstrap helper in `research/journal_evaluation.py`, with targeted tests on synthetic fixtures. `research/journal_multiseed.py` adds shared group draws across fitted seeds, separate seed variability, paired class coverage and multiplicity-adjusted intervals. A [12-condition development pilot](JOURNAL_DEVELOPMENT_MATRIX.md) completed and passed raw-record verification. Cross-domain contrasts and the complete final evaluation runner remain pending and must follow the rules above. Development checks do not establish independent test accuracy.

The subsequent `research/journal_training.py` and source preparation/worker scripts implement only the source-fitting stage. Their checkpoints and development measurements are separate from a final holdout result; no website detector changes automatically.

## Open-data amendment — 3 November 2026

The user subsequently requested a directly downloadable alternative to FF++ access. [The open-data preparation record](JOURNAL_OPEN_DATA_ALTERNATIVE.md) selects DeepfakeTIMIT HQ plus matched VidTIMIT original frames. Keep the previously selected source sample and 12-comparison primary family. The external selection is all 320 HQ source utterances, one center frame per class, with 16 known connected subject-pair groups. This small legacy dataset narrows the external claim and cannot satisfy a promised 0.05 class-rate precision. The preparation rule fixes original-guided shared crop boxes before degradations; no face detector is rerun on transformed images. Acquisition and crop verification completed: 600 prepared crops and 40 explicit preparation-failure records, with all 16 groups represented. The prior FF++ artifact is preserved; a new sample-plan amendment and crop binding record the replacement. The final evaluation remains disabled pending further audits, the failure-aware runner, timing and executable freeze bindings.
