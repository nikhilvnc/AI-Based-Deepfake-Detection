# Final evaluation protocol — 4 November 2026

This closes executable RQ1/RQ2 choices under [JOURNAL_SCOPE_REVIEW.md](JOURNAL_SCOPE_REVIEW.md). The final run is `output/research/journal-final-v1-20261104`; its `status.json` is authoritative for completion. Results are not available merely because a protocol is frozen. The website and its deployed models are unchanged. RQ3 remains deferred.

## Data and claim boundary

Use all 1,106 previously selected OpenForensics test crops from 512 known source groups (580 real, 526 fake). This source test was historically inspected. The audited source manifest contains 9,942 crops after the recorded quarantine; source identity fields are unknown. Do not describe these source groups as verified independent people.

The fresh external selection is 640 DeepfakeTIMIT HQ/VidTIMIT center-frame records: 320 real and 320 fake, connected through 32 subjects into 16 subject-pair groups. Original-guided fixed boxes yield 600 usable crops, equally balanced. The 40 frame-alignment failures remain explicit eligible records, giving 93.75% preparation coverage in each class. This evaluates prepared still crops from an older controlled face-swap dataset, not videos, modern generators or deployment face finding. All related utterances and derivatives stay in the same group.

The predeclared cross-dataset screen compares all 9,942 source crops with 600 external crops using a 64-bit DCT perceptual hash and Hamming distance at most four. It found no candidates among 5,965,200 comparisons; minimum distance was six. Specification, signatures and report are under `output/research/journal-cross-dataset-audit-20261103`. This is an incomplete heuristic screen, not proof of identity independence or no pretraining overlap. Earlier source quarantine records remain intact.

## Configurations and processing

Retain the source-selected ImageNet1K_V1 frozen ResNet18 and ViT-B16 encoders, each with three classification-only linear BCE heads (seeds 17, 42, 73). Both selected learning rate 0.003 from the matched source-development budget. No head, threshold or preprocessing choice uses external classifier scores. The source-stage freeze records initialization, weighted loss, optimizer and 30-epoch fitting; this is a detector-configuration comparison, not a causal architecture experiment.

Each selected head retains its source-calibration threshold: maximum balanced accuracy, then lower FPR, closest to zero logit, then higher threshold. Use actual raw logits for AUROC and AP; no reconstructed logits or calibrated-confidence claim.

The 12 conditions and exact Pillow recipes in [JOURNAL_PROTOCOL.md](JOURNAL_PROTOCOL.md) are retained: baseline; JPEG 90/70/50/30; bilinear resizing to 75/50/25% and restoration; GaussianBlur radius 0.5/1/2 pixels; resize 50% then JPEG 50. All start from the same fixed RGB 224-square canvas. Apply identical processing to both classes. No face redetection follows processing.

## Estimation and failure handling

- Report each seed's available-case AUROC, AP with prevalence, balanced accuracy, fake recall, FPR, confusion matrix and class-specific failures/coverage for every condition.
- Main paired estimates use one common successful cohort across all 12 conditions and all three seeds within each configuration/domain. Preserve original available-case records separately.
- Primary contrasts are JPEG 50, resize 50 and blur radius 1 against baseline, for two configurations and two domains: 12 comparisons. Resample connected groups with replacement 2,000 times using seed 20261103. The same group draws carry all conditions and heads together. Report pointwise and Bonferroni family-adjusted percentile intervals; adjusted tails have limited Monte Carlo resolution at this draw count.
- Report seed standard deviations separately. Seeds and transformed images are not additional independent subjects. Intervals are conditional on these fitted heads. Suppress intervals with fewer than two groups or fewer than 95% valid two-class resamples.
- Baseline AUROC and class-rate intervals are pointwise group-bootstrap estimates on the common cohort, not additional primary tests. Descriptive configuration differences are not causal architecture effects.
- External-minus-source degradation contrasts are exploratory, with pointwise intervals. Known groups do not overlap across domains, so their groups are sampled separately. Unknown identity overlap remains unresolved. Different content, forgery, encoding and crop histories prevent causal attribution solely to domain shift.
- Preparation, decoding and processing failures receive explicit null scores and reasons. File/hash changes, nonfinite scores or model failures stop the run. No missing score is silently converted to a real prediction.

## CPU evidence and resource decision

Controlled source-development timing completed on Intel Core i5-13500H, 16 logical cores and approximately 16.9 GB RAM; Windows 11, Python 3.12.14, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, NumPy 2.2.5 and Pillow 11.2.1. CPU float32 uses four intra-op and one inter-op threads, 10 warm-up and 100 timed repetitions. One encoder is shared by all three heads. Model loading is recorded separately. Cached-byte decoding excludes disk I/O; explanations and probes are not timed.

| Configuration | Batch | Score-only median / p95, seconds per batch | Decode/normalize/score median / p95 |
| --- | ---: | ---: | ---: |
| ResNet18 linear heads | 1 | 0.0448 / 0.0483 | 0.0523 / 0.0566 |
| ResNet18 linear heads | 16 | 0.4540 / 0.4874 | 0.5474 / 0.5725 |
| ViT-B16 linear heads | 1 | 0.2669 / 0.2774 | 0.2737 / 0.2850 |
| ViT-B16 linear heads | 16 | 3.5120 / 7.9999 | 7.9476 / 8.3482 |

Full repetitions and loading measurements are preserved under `output/research/journal-cpu-20261103`. Larger ViT batches were substantially variable; these measurements do not establish real-time deployment performance. Based on development timing, final execution processes ResNet18 conditions in batches of 12 and ViT conditions singly, reusing each encoder output for three heads. This changes scheduling, not image processing or selected models.

The final scoring implementation reproduced all 432 previously saved logits exactly on six source-development images, both configurations, all conditions and seeds. Median all-condition time per image was 0.3873 seconds for ResNet18 and 3.1660 seconds for ViT. Extrapolating to 1,706 prepared images gives about 101 minutes, excluding loading, validation, writes and reporting. This small development check is a feasibility estimate, not a guarantee or final accuracy result.

Validation completed with 33 targeted tests across final inference/statistics, precision and multi-seed helpers. Coverage includes raw-logit preservation, failure expansion, batching consistency, rejection of corrupt resume records, cumulative saved-time recovery, joint cohorts, shared/independent domain resampling, seed variation, empty cohorts, integrated report generation and protection of completed runs. Synthetic fixtures are implementation checks, not study evidence.

Retain the two-hour cumulative inference cap across resumes, counting validation and model loading. Statistical reporting follows inference and is timed in total execution, outside the inference cap. The report/prediction storage cap is 1 GB. No automatic extension, sample truncation or result-based change is permitted. An interrupted/over-budget matrix is marked incomplete. Preserve earlier configurations, checkpoints and reports.

## Execution and artifacts

**Completed and verified:** The run finished all 3,492 model/image entries and 125,712 records in 103.66 minutes including reporting. Independent audit reproduced all 144 absolute metric tables and 12 primary paired intervals. See the [results review](JOURNAL_RESULTS_REVIEW.md) and [generated tables/figures](../output/research/journal-results-20261104/results.md). The launch record below is preserved as history.

The final freeze was created on 4 November 2026, before fresh holdout classifier inference. Its canonical SHA-256 is `f32dd75599005682d624ffaaba870b70011a5d49f42cd2417ed53e2efbb53ef5`. The background worker has been launched; this statement is a launch record, not a completion claim. Live state is in `output/research/journal-final-v1-20261104/status.json`; worker logs are `output/research/journal-final-worker-20261104.log` and `output/research/journal-final-worker-errors-20261104.log`.

`scripts/run_journal_final.py --freeze` validates source selection/thresholds, audit results, development regression, timing and all input hashes, then writes the final protocol. Only `--execute` can score final inputs. The freeze binds code/environment, weights and heads, thresholds, input/lineage hashes, preparation failures, condition grid, analysis and stopping rules. Every eligible model/image has an atomic prediction file containing 36 score-or-failure records; completed records are verified before a resume. A lock prevents simultaneous workers.

The complete matrix has 3,492 model/image entries and 125,712 score-or-failure records. Expected preparation failures account for 2,880 of those records. Completion additionally requires `metrics.json` and `report.md`; a partial prediction folder is not a completed result. Read `status.json` for actual progress. Do not modify frozen scoring code or restart a completed run. Any later correction requires a separate identified reanalysis.

Remaining manuscript work includes result verification, plots, a dataset/provenance ledger and bounded discussion. The closest ITT 2025 full-text comparison and target-journal fit remain unresolved. Neither novelty nor acceptance is established. Dataset permissions and derivative-sharing restrictions documented in the open-data record still apply.
