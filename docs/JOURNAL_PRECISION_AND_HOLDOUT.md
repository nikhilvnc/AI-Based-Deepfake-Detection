# Precision planning and holdout preparation — 3 November 2026

This stage implements the sample-planning step of [the governing scope](JOURNAL_SCOPE_REVIEW.md). No model inference, additional training or application changes occurred. The user confirmed that neither FaceForensics++ nor Celeb-DF access has been obtained. The final run remains unfrozen.

## Completed precision calculation

The [reproducible calculation](../scripts/plan_journal_precision.py) uses the verified 48-image, 32-group development pilot. It draws whole groups with replacement at hypothetical group counts 32, 70, 128, 256 and 512. Each sampled group retains all images, conditions and fitted seeds. AUROC is computed from raw-logit pairwise concordance with half-credit for ties; a group-weighted calculation avoids materializing duplicate crops. The reported change averages the three fitted seeds. Seed variability remains separate.

The [complete scenario table](../output/research/journal-precision-20261103/report.md) and [machine-readable results](../output/research/journal-precision-20261103/precision.json) contain 2,000 resamples per scenario, with pointwise and family-size 12/18 widths. These are central widths of an empirical sampling distribution, not nested confidence-interval coverage estimates, power estimates or external-domain precision guarantees. Only 32 real groups inform every scenario; larger counts extrapolate the same limited empirical distribution. Adjusted tail quantiles are especially approximate with 2,000 draws. The final bootstrap count is not changed by this planning run.

For orientation, the largest family-12 half-width among the six primary contrasts was about 0.0685 at 70 hypothetical groups and 0.0245 at 512. These findings support budgeting, not selecting an external sample count until an interval looks favorable. Do not infer external robustness or a statistically established effect from them.

The independent Bernoulli worst-case normal approximation gives 385 independent observations **per class** for a 95% interval half-width near 0.05. It does not mean 385 frames, crops or repeated derivatives meet that target. The source inventory has blank identity metadata for all 9,942 crops; its groups are known source connections, not verified distinct people. The original audit's `known_identity_count: 0` is consistent with this limitation.

## Prospective sample and resource decision

[sample-plan.json](../output/research/journal-evaluation-plan-20261103/sample-plan.json) records these choices separately from the preserved source-training freeze:

- **Reused source evaluation:** 512 of 944 eligible known source groups, selected by a fixed hash ordering without consulting scores. Retain every crop in each selected group: 1,106 images, 580 real and 526 fake. The [selected manifest](../output/research/journal-evaluation-plan-20261103/reused-source-selection.csv) is fingerprinted. This source partition was historically inspected and remains explicitly reused.
- **Preferred fresh candidate:** the official public FaceForensics++ test partition, Deepfakes method, c23 baseline, nominally 140 original and 140 manipulated sequences. Propose one center frame per sequence with fixed crops before degradation. Actual files, permitted access, decoder and crop/failure rules must be bound before inference. Counts are conditional on media availability and eligibility; missing files must not trigger score-based replacement.
- **Initial primary family:** two configurations × three primary degradations × two domains = 12 comparisons. Previously inspected Swappir/Roop/HiDF remain separate exploratory evidence. A second fresh external domain is deferred; no cross-domain consistency claim across multiple external domains is planned.

Choosing 512 source groups retains substantial source coverage while leaving runtime margin for an external domain. This is a prospective resource/precision compromise, not a claim that the 0.05 target is met on unknown identities. The 1,386 nominal images project to about 4,977 seconds (83 minutes) using the pilot's wall time per image across both configurations and all conditions. This excludes unmeasured acquisition/crop preparation and is not controlled CPU latency. Keep the 7,200-second final-inference stop-and-report cap; never silently drop unfinished conditions.

At planning time, `data/research` occupied 4,762,050,228 bytes, leaving 10,237,949,772 bytes under the 15 GB dataset cap. Check actual requested downloads and temporary extraction before acquisition; available budget is not an estimate of candidate size.

## Official metadata audit and candidate assessment

The author repository documents sequence-to-source mappings and donor/target filenames, with access provided after an accepted request. These links support a stronger audit than an anonymous image mirror. Use the official path and preserve its partition definitions. [FaceForensics++ documentation](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md)

The local [metadata audit](../output/research/journal-holdout-inventory-20261103/audit.json) fingerprints the public train/validation/test pair lists and source-video mapping. It joins donor/target pairs and sequences cut from the same original video **globally** before counting groups. Its test inventory has 70 listed pairs, 140 original sequences and 69 connected components. Two components also touch other official partitions. This is a result of our metadata analysis, not a publisher assertion about identity overlap. No FF++ partition trained the current heads; those links therefore do not establish leakage into this project's downstream training. They still require disclosure and preservation in global grouping. Repeated people can merge additional components; sequence mapping alone cannot rule them out.

This candidate cannot promise the desired class-rate precision: 69 groups are substantially fewer than the independent-unit reference. As an illustration only, one independent Bernoulli value per group at worst-case probability 0.5 gives a normal-approximation half-width about 0.118. Actual image-weighted class metrics require the declared group bootstrap. Accept this as a bounded external dataset analysis with measured uncertainty, or revise the design prospectively after further inventory—not after detector scores are viewed.

Celeb-DF is a fallback candidate, not an acquired or selected second holdout. Its authors also require an accepted request; the project lists 518 test videos. Video count alone cannot establish donor/target identity independence. We have not audited its graph or scored its media. [Celeb-DF author repository](https://github.com/yuezunli/celeb-deepfakeforensics)

## Access request ready for the researcher

Use the [official FaceForensics++ access form](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform). It requests your name, email, affiliation, advisor's name/email, project purpose and agreement to the dataset terms. No form or email has been submitted. Those personal/institutional details and the researcher's agreement must be supplied by the researcher; the public metadata audit does not grant media access.

Suggested research-purpose text:

> I am conducting a B.Tech final-year research project on still-image facial deepfake detection under dataset shift and controlled JPEG compression, resizing and Gaussian blur. I plan to evaluate fixed facial crops extracted from a predeclared FaceForensics++ public test subset using ImageNet-initialized frozen ResNet18 and ViT-B/16 encoders with source-trained linear heads. The study will preserve source/donor/target grouping, apply identical processing to both classes, report raw-logit AUROC and class-specific errors with paired group uncertainty, and measure CPU cost. The data will be used for academic research and education under the dataset terms, with appropriate citation.

After access is granted, inspect the authorized download script and obtain only the selected method/quality/partition within the budget. Do not substitute an unverified mirror. The separate hidden benchmark submission service is not the proposed evaluation route.

## Validation and remaining work

Eight new targeted tests passed: weighted AUROC agrees with explicit repeated groups including ties; seeds stay paired; failures retain coverage; inconsistent metadata is rejected; original-video links merge connected groups, including across official partitions. All historical checkpoints and outputs remain unchanged.

Before a final freeze: acquire authorized media, verify file availability/bytes and cross-dataset lineage, settle center-frame decoding and fixed-crop eligibility, implement final failure-aware inference and descriptive cross-domain contrasts, and measure controlled CPU latency. Complete the frozen artifact bindings only then. Optional RQ3 remains deferred; journal-specific fit and the closest ITT 2025 full text remain unresolved.
