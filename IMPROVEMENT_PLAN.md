# Prioritized generalization improvement plan

1 November 2026. **Proposal, not an executed training result.** The user explicitly requires approval before implementation of the selected approach and before long training/substantial downloads. This document is the concrete approval package. Diagnostic scripts/tests are complete; production/research training code is unchanged.

## Decision

Keep ResNet18 as the inexpensive control. First repair split/provenance/measurement safeguards, then run **one two-arm augmentation pilot** on the same deterministic source training subset. Do not add an architecture, alter optimizer, change supervision and add data simultaneously. Broader, group-separated manipulation training is the strongest substantive next direction, but new data/identity/permission work must precede that larger experiment.

The pilot answers whether a bounded continuous degradation recipe helps development robustness compared with the current four fixed probes. It cannot demonstrate generalization to unknown generators by itself. The existing probe diagnostics failing to recover external recall do not prove that training with randomized degradations will fail; they do make large gains uncertain. Report a negative pilot and stop augmentation-only iteration if it brings no credible benefit.

## Ranked candidate matrix

| Priority | Candidate and mechanism | Supporting evidence | Cost/complexity | Data, leakage and validation risks | Disadvantage / decision |
| --- | --- | --- | --- | --- | --- |
| Prerequisite | Token-aware source checks, asset/code fingerprints, raw logits, separate losses and new partition audit | Reproduced guard defect; lost probability ranks; near-duplicate dev/cal pairs; missing logs | Low/medium engineering; CPU smoke only | Must preserve old artifacts and quarantine linked families in a new manifest | Necessary measurement work; not an accuracy improvement |
| 1 substantive | Multi-domain, real/fake balanced training; donor/target/identity connected groups | Both architectures separate source but collapse on Swappir; source manipulations are narrow | Medium/high; roughly 2–5 h per full ResNet arm depending on sample count | Verified rights, generator metadata, whole-group splits; no inspected Swappir image reused as independent test | Most relevant intervention; mixing domains can introduce new dataset-label shortcuts |
| 2, first pilot | Continuous, mild, class-independent degradation augmentation | Measured context/frequency/processing shifts; prior work supports testing JPEG/blur diversity | Low; proposed two-arm 45–90 min total including smoke/evaluation | Existing data only; tune on audited development, not Swappir or source test | May destroy cues or leave generator shift untouched; no guaranteed transfer |
| 3 | Separate backbone/head LR, schedule or frozen-BN ablation | Uniform LR and source BN are plausible contributors, not demonstrated causes | Low/medium; one change per arm, approximately a baseline run each | Same data/split and seeds; compare worst-development-domain recall | Do not bundle these with the first augmentation arm |
| 4 | Classification-only vs joint localization loss | Coarse face-region masks and unlogged component losses | Low implementation; one matched run | No external mask truth; keep data identical | Might lose useful spatial supervision; need evidence before adopting |
| 5 | Domain-support and abstention model, separately validated | Source correctness confidence fails externally; no OOD gate | Medium; needs diverse development domains and independent calibration | Source-only distance cannot guarantee OOD rejection; do not tune cutoff on failed Swappir test | Can reduce coverage without improving authenticity ranking |
| 6 | ConvNeXt/EfficientNet/frequency fusion/multi-scale architecture | No architecture-specific failure isolated; existing backbones agree in decisions | High relative to CPU budget | New seeds/provenance and fair parameter/runtime comparisons | Defer; more capacity/complex loss is not justified now |

Differential LR, scheduling, clipping, regularization, gradual unfreezing and BatchNorm policies remain separate candidates, not simultaneous “best practices” added without attribution. Domain-balanced batches should also cap contributions from a single connected source family. Leave-one-domain-out evaluation is meaningful only once multiple independently curated domains exist.

## Relevant primary evidence

- [Wang et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html) motivates testing JPEG/blur diversity for generalization; its generator/benchmark results are not evidence that our face-swap experiment will improve.
- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) motivates a small raw-logit calibration comparison. Calibration cannot repair chance-level ranking.
- [Ovadia et al., NeurIPS 2019](https://arxiv.org/abs/1906.02530) shows why source calibration should not be equated with reliability under shift. It supports testing abstention separately, not promising a guarantee.
- [Swappir paper](https://arxiv.org/abs/2507.21905) studies difficult processing and wild-domain conditions. Our selected GPEN LFW/SimSwap pair subset is not its complete benchmark.
- [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) provides a protocol/preprocessing comparison reference. No reproduction is claimed and its dataset mirrors do not replace source permission checks.

## Dataset acquisition decision table

Checked against publisher sources on 1 November 2026. No dataset download or access request was made during this audit.

| Dataset | Access, rights and labels | Proposed role / decision |
| --- | --- | --- |
| [OpenForensics](https://zenodo.org/records/5528418) | Existing bounded subset; official record CC BY 4.0, real/fake and face polygons; generator/identity detail insufficient | Preserve baseline; create audited v2 grouping for pilots. Existing source test is already inspected. |
| [Swappir](https://huggingface.co/datasets/Sumsub/Swappir) | Public individual ZIPs; card CC BY-NC 4.0; third-party terms remain. Existing 500 pairs have donor/target strings and GPEN processing. Full card size about 117 GB, incompatible with budget | Reuse existing subset only for labeled exploratory diagnostics. Potential new methods/identities for development require connected-group exclusion of all inspected families and prospective reservation. A new method on the same subjects is not automatically independent. |
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | Official access request and dataset Terms of Use; code MIT is not the data license; multiple manipulation families and video/source relationships | Valuable future training/validation, not immediate acquisition. Do not bypass the user's earlier access-delay concern with unverified mirrors. |
| [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics) | Publisher requires a form and acceptance before sending links; 590 celebrity-real, 300 additional real and 5,639 synthesized videos; dataset terms apply | Candidate final untouched holdout if access is granted; do not select models on it. No request sent on user's behalf. |
| [DFDC](https://ai.meta.com/datasets/dfdc/) | Publisher describes preview 5k/full 124k videos, paid consenting actors and eight full-dataset methods; routes through official download/competition access | Full data unsuitable for 15 GB. Only a metadata-verified authorized subset after access/terms/size confirmation; no claim of currently anonymous download. |
| [DeeperForensics](https://github.com/EndlessSora/DeeperForensics-1.0/blob/master/dataset/README.md) | Official dataset guidance and source relationships; large video collection and controlled perturbations | Do not assume complete access or small storage; defer pending authorized subset and exact byte inventory. |
| [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) | Public ZIPs, card describes wiki real, InsightFace, SD1.5 and inpainting, four 30k-image parts, about 5.07 GB total archive size. **License metadata says OpenRAIL while README embeds Apache-2.0; real images derive from IMDB-WIKI.** | Promising separate generator domain, but rights discrepancy and inherited image terms are unresolved. Do not acquire or call it cleanly licensed until resolved. Full archive+extraction could exceed remaining headroom. |

Multi-domain labels must be balanced **within each domain**, not “all source A real, all source B fake.” Record manipulation family, processing family, original/donor/target, video, frame, identity (unknown explicitly), license, revision and acquisition checksums. Shared families across methods belong to one connected component. Missing identities remain a limitation; automated face recognition is not silently assumed.

## Proposed initial experiment for approval

Experiment family: `resnet18-augmentation-pilot-v2` (not created as a trained run).

1. Implement the guard/provenance/logit fixes and add tests. Build a separate v2 manifest, preserving original files. Review the three near-duplicate dev/cal pairs at original-source level, link their source families, and quarantine whole implicated families from development/calibration in this pilot. Expand candidate screening without using detector outcomes. Do not report the v2 model against the old source score as a strictly matched clean benchmark.
2. Select at most 2,000 training crops, approximately balanced by class using a deterministic connected-source selection with seed 42; freeze the exact count and fingerprint before training. No external images enter fitting. Both arms use the same examples, initialization, row order and loss weights.
3. Arm A: existing four-probe augmentation, probability 0.5. Arm B: probability 0.5 applies one uniformly selected mild transformation: JPEG integer quality 60–95; blur radius 0–1; bilinear scale 0.5–1 followed by restoration; Gaussian pixel noise sigma 0–2/255; brightness/contrast factors 0.9–1.1. Exactly one recipe is tested. Keep masks unchanged for photometric operations; resize/restoration must preserve coordinates. Do not add rotations, crops or video-codec simulation in this first arm.
4. Both arms: ImageNet ResNet18 fresh initialization from the existing pinned weights; 3 epochs, batch 16, AdamW lr 1e-4, weight decay 0.01, joint loss coefficients 1/1/1, FP32 CPU, four Torch threads, zero loader workers, seed 42. Keep all BN layers under the baseline update policy. Use separate augmentation RNG so differing random draws do not change epoch row order.
5. Smoke before pilot: tiny synthetic/tiny training-only subset; forward/backward, finite losses/gradients, save/load equality, interruption/resume equivalence, mask registration and small evaluator run. Stop on any failure. No production checkpoint adoption.
6. Select only on a fixed v2 development panel: original crops plus predefined mild corruptions held constant across arms. Save raw logits, epoch classification/BCE/Dice loss, dev loss, per-class recall, AUROC/AP, gradient norm, parameter status, BN summaries and elapsed time. Evaluate source calibration only after arm settings are frozen. Swappir may receive **one final exploratory comparison per arm**, not repeated threshold/recipe tuning. Source test stays closed during pilot selection.

### Cost and resource envelope

Historical full ResNet training took 117.59 min. Linear sample/epoch extrapolation gives about 12 min per pilot arm; startup, diagnostics, I/O and contention make **45–90 minutes total** a conservative planning range, not a promise. CPU only; no GPU AMP. Batch 16 worked previously, but available RAM was only about 5.5 GiB at audit. Measure the smoke run peak; reduce **both** arms to batch 8 and re-freeze configs if memory is insufficient. Run arms sequentially; do not compete with interactive app inference. No dataset download. Allow up to 1 GB extra checkpoint/optimizer/feature output; dataset remains about 4.63/15 GB. Re-check free disk and all running workers before launch.

### Success/failure criteria fixed in advance

- Technical: all required safeguards/tests pass, fingerprints and sample sets agree, all scores finite, resumability verified. Otherwise no pilot.
- Pilot usefulness: B improves mean corrupted-development balanced accuracy by at least 2 percentage points, retains clean-development fake recall within 2 points of A, and has a positive paired connected-group bootstrap interval for the aggregate corrupted-development correctness difference. Multiple views of an image stay in the same resampled group. These are **development selection criteria**, not proof of external generalization.
- Failure: no such gain, poor recall/coverage, instability or destroyed localization alignment → reject the recipe; do not search additional recipes against Swappir.
- External success is **not yet testable credibly**: no untouched external holdout has been acquired/reserved. A gain on inspected Swappir is exploratory only. To claim generalization, pre-register an independent-domain comparison before opening its predictions, require better AUROC and fake sensitivity at a source-calibrated FPR operating point, with positive paired clustered uncertainty and no collapse in real specificity. Define numerical operating targets using application requirements before final testing.

## Full evaluation and uncertainty design

Use six explicit roles: group-separated training; model-selection development; disjoint calibration; source test; external development/validation domains; final untouched external domain. Do not merge development and calibration because both are “validation.” Repeated seeds (42,43,44) are a later confirmation stage, not automatically approved by this pilot. When multiple domains exist, train on selected domains, select using excluded development domains, and repeat feasible leave-one-domain-out folds without opening the final holdout.

Report raw and calibrated accuracy/balanced accuracy, real/fake precision/recall/F1, specificity/sensitivity, FPR/FNR, AUROC, step-integral AP, Brier, ECE with bin counts, confusion matrices, accepted coverage/error and clustered intervals. Undefined precision stays unavailable when no positive predictions exist. Pair comparisons by exact sample hash; cluster all identities/sources and all corruptions together. Do not interpret degenerate bootstrap intervals as a deployment guarantee.

Keep four objects separate: detector fake score; calibrated class probability; distribution-support score; accept/abstain decision. For an initial support experiment, fit feature reference statistics only on training, choose support and acceptance policies using separate development/calibration domains, and evaluate rejection of unseen shifts without modifying final-test cutoffs. The present centroid diagnostic is insufficient to choose a distance threshold. Report accuracy and coverage together; abstaining everywhere is not detector improvement.

**Approval requested:** implement safeguards and the above two-arm pilot, capped at 90 minutes of training/evaluation and 1 GB additional output, with no new dataset downloads. If runtime exceeds the cap, stop at a saved checkpoint and report partial progress; do not claim a completed comparison. Multi-domain acquisition and final testing require a separate concrete proposal after rights/size/grouping checks.

## Approved pilot implementation — 2026-11-02

The user approved the safeguards and two-arm pilot. Implementation and validation are complete (80 tests passed; real-ResNet resume and batch-16 smoke passed). The bounded background worker has been launched. Results remain pending until evaluation completes. The current protocol, live status and logs are under `output/research/augmentation-pilot-v2-20261102/`; see `docs/AUGMENTATION_PILOT.md`. Earlier pending-approval statements describe the original audit stage and are superseded by this update. No application detector was replaced and no improvement claim is yet supported.
