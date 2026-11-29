# Journal scope alignment

Adopted on 3 November 2026 following the user's instruction. Governing document: [JOURNAL_SCOPE_REVIEW.md](JOURNAL_SCOPE_REVIEW.md). This implementation map does not alter that review or freeze an experimental protocol.

## Research objective

**Author review — 25 November 2026:** The user selected a journal-neutral manuscript and supplied four author names in order: Vadla Nikhil Chandra, Thalugula Trishank, Prashanth Kummari and Aiswarya Panda. An editable [Word review copy](../output/journal-review-20261125/Deepfake_detection_author_review.docx) has been rendered and inspected on all 12 pages. Renewed verification reproduced all 144 absolute metric tables and 12 primary intervals. Affiliations, correspondence, declarations, closest-paper full text and a permitted public release remain open in the [readiness record](JOURNAL_SUBMISSION_READINESS.md). The earlier SN Computer Science target is not selected. No new experiment or submission was performed.

**Manuscript stage — 4 November 2026:** A [journal-neutral draft](JOURNAL_MANUSCRIPT_DRAFT.md) now reports the completed RQ1/RQ2 methods, results and discussion, with directly populated numeric tables, linked figures and an evidence ledger. [Outstanding submission items](JOURNAL_SUBMISSION_READINESS.md) are explicitly separate from completed empirical work. No new training, threshold adaptation, optional RQ3 experiment or website feature was added.

**Journal preparation — 4 November 2026:** A [manuscript draft](JOURNAL_MANUSCRIPT_DRAFT.md), [verified journal comparison](JOURNAL_TARGET_REVIEW.md) and [provisional structured abstract/cover letter](JOURNAL_TARGET_ADAPTATION.md) are prepared. Paid OA options are included as requested. The closest-paper author metadata is resolved, but full-text comparison, author declarations, target selection and a permitted public release remain open. No submission has been made. The citation revision preserves the original draft and all result tables.

**Completed results — 4 November 2026:** The frozen RQ1/RQ2 run is complete and verified. [The results review](JOURNAL_RESULTS_REVIEW.md) documents strong source ranking, poor external ranking and zero external baseline fake recall for both configurations at their source-selected thresholds. All 144 metric tables and 12 primary intervals were independently reproduced. Manuscript and journal preparation now use these findings; optional RQ3 and application changes remain deferred.

**Current execution reference — 4 November 2026:** [Final evaluation specification](JOURNAL_FINAL_EVALUATION.md). Controlled CPU timing, cross-dataset screening and a 432-logit development regression check are complete. The new failure-aware runner covers joint-condition group uncertainty, baseline class-rate intervals and descriptive cross-domain contrasts. Consult `output/research/journal-final-v1-20261104/status.json` for actual freeze/execution/completion state. Older pending-status paragraphs below record prior stages. The app models remain unchanged.

Working title: *AI-Based Facial Deepfake Detection under Dataset Shift and Image Degradation: A Controlled Empirical Study*.

Main question: How do JPEG compression, resizing and blur affect the detection performance of selected AI models on familiar and unfamiliar facial-manipulation datasets?

RQ1 compares detector configurations across source and external domains. RQ2 measures paired processing effects within domains and descriptive differences between domains. RQ3, if retained, compares a fixed class-balanced augmentation recipe with its matched control; it is a confirmatory extension of an inspected pilot.

Here, real means no labeled facial forgery, not necessarily an unedited photograph. Original means the dataset-provided baseline. Fixed prepared crops define the main unit of analysis; neither live face-finding performance nor video-level accuracy follows from this study.

## Implementation inventory and required work

| Component | Existing foundation inspected | Required alignment / remaining work |
| --- | --- | --- |
| Data isolation | `research/protocol.py` checks tokenized source/identity overlap, hashes, and connected groups; pilot preparation quarantines identified duplicate families | Establish one audited main-study manifest and document unknown identities, near-duplicate limits, official splits and dataset roles. Do not silently reuse original uncorrected partitions. |
| Model comparisons (RQ1) | `research/model.py` implements ResNet18, a deepfake-pretrained ViT adapter, and a small scratch CNN with joint classification/localization | Document fair supervision and selection budgets. A general-purpose pretrained ViT and a published detector baseline are not established by these existing implementations. Decide feasibility before adding them; keep the existing ViT as a legacy configuration. |
| Processing matrix (RQ2) | `scripts/extract_research.py` uses four fixed legacy probes | Add a versioned configurable degradation grid and paired per-condition records after design choices are settled. The review's JPEG/resize/blur levels are candidates, not frozen defaults. Hold crop coordinates fixed. |
| Ranking metrics | Schema-2 extraction saves raw `logit` and `probe_logits` with fingerprints | Ensure primary AUROC is computed directly from saved logits for every condition. Existing pilot reporting still passes sigmoid scores to its raw metrics branch; raw-logit storage alone does not establish raw-logit AUROC reporting. Do not pass logits into Brier/ECE probability calculations. |
| Operating points | Existing calibration/threshold helpers | Predeclare a source-only threshold rule, freeze it, and report class-specific outcomes and scored coverage at that operating point. Application confidence and heuristic thresholds are not manuscript validation. |
| Paired uncertainty | `research/statistics.py` and pilot evaluation have connected-group bootstrap of correctness differences | Extend to the declared main metric differences, pairing all conditions within groups. Report cross-domain contrasts descriptively. Training-seed variability must be separate. |
| Training variability | Historical main runs and pilots are predominantly one-seed configurations | Plan three seeds as the review's practical starting point, subject to a documented compute budget. Do not treat a seed sweep as new population samples. |
| Augmentation (optional RQ3) | Two-arm augmentation pilot and reports exist | Preserve the negative result. Include a matched confirmatory extension only if it remains necessary to the chosen paper; do not relabel the inspected pilot as an untouched confirmation. |
| Final evaluation | OpenForensics, inspected Swappir/Roop and HiDF results exist | These inspected results support historical/exploratory analysis. Reserve at least one fresh independently sourced holdout after protocol freeze; assess group count and precision. Two distinct external domains are a recommendation for stronger cross-domain consistency claims, not a universal journal rule. |
| Efficiency | App and extraction code record elapsed time | Add a controlled score-only CPU timing protocol with warm-up, repetitions, batch/thread settings and loading treatment. Measure optional probe/explanation overhead separately. |
| Reproducibility and paper | Checkpoint/config hashes, reports, dataset manifests and historical documentation exist | Produce a run ledger linking each manuscript number to a frozen protocol, code/environment, seed, data role and permitted predictions. Add source/external tables, degradation curves, paired intervals and bounded conclusions. |

Inventory is based on targeted code/document inspection, not a new experiment or exhaustive audit. Implementation gaps are not new empirical results.

## Work that is not part of this journal plan

The existing image/video app can remain as an engineering demonstration. No new video/temporal detector, whole-scene generator classifier, animal landmark system, audio detector, identity verifier, adversarial defense or exact-pixel localization is planned for the paper. The previous proposal for learned detector fusion and confidence/abstention research is deferred because it answers a different research question.

Grad-CAM remains supplementary unless a separate quantitative study is justified. UI polish, PDF styling and application screenshots do not establish journal novelty. Existing functionality is retained; historical data and reports are not deleted or rewritten to fit the new narrative.

## Execution sequence

1. Compare the closest full papers named in the review and build a contribution matrix. Identify whether the intended journal accepts the proposed replication/empirical extension. Novelty remains unresolved.
2. Close and document model configurations, supervision, audited splits, processing definitions, primary contrasts, threshold rule, sample/group precision, seed budget, timing procedure and stopping rules. Mark the protocol as draft until these choices are complete.
3. Implement only the missing evaluation/training components needed by that protocol, with checks for pairing, raw-logit ranking, leakage guards, fingerprints and reproducible transforms. Validate plumbing using development data or synthetic fixtures; these checks are not paper results.
4. Run source/development and explicitly exploratory analyses, select configurations using allowed data, and freeze the complete final evaluation package before inference on fresh holdout data.
5. Execute frozen holdout evaluation and write the paper from measured outcomes, including negative results, coverage failures and uncertainty. Record any deviation as exploratory or a separate follow-up.

## Progress update — 3 November 2026

Completed the targeted [closest-study comparison](JOURNAL_RELATED_WORK.md) using four full-text manuscripts and the publisher-indexed abstract for ITT 2025. The full ITT paper and journal-specific fit remain unverified. The user confirmed that no journal has been selected.

The [v1 development protocol](JOURNAL_PROTOCOL.md) now specifies a classification-only frozen-feature ResNet18/ViT-B16 comparison, three head-fitting seeds, 12 controlled input conditions, three primary degradation contrasts, source-only threshold selection, paired uncertainty, failure reporting and CPU budgets. Optional RQ3 is deferred. This is a practical configuration comparison, not a causal architecture study or a new detector claim.

`research/journal_evaluation.py` implements deterministic transforms, raw-logit AUROC/AP, threshold selection and per-seed paired group bootstrap. Focused synthetic tests verify these measurements. The machine-readable configuration remains explicitly unfrozen, with final-holdout execution disabled. Required next bindings are the audited source manifest and precision plan, general-purpose ViT acquisition/encoder path, fitted heads/thresholds, independent holdout and frozen executable runner. No new training, dataset acquisition, detector benchmark or app model change was performed in this protocol-preparation stage.

## Source implementation update — 3 November 2026

The [source-fitting stage](JOURNAL_SOURCE_STAGE.md) completed using an audited 9,942-crop manifest, verified general-purpose ViT weights, frozen-encoder extraction, resumable feature caches, three-seed head fitting and development-only selection. Source test and all external data were excluded from fitting. Both configurations selected learning rate 0.003 and retain three heads with source-calibration thresholds. These are development results, not independent test results.

The [development degradation check](JOURNAL_DEVELOPMENT_MATRIX.md) also completed: 48 images from 32 known connected source groups, both configurations, all three selected seeds and all 12 conditions. All 3,456 raw-logit records passed grid/provenance verification; baseline logits exactly reproduced source-stage predictions and absolute metrics reproduced from saved logits. Multi-seed paired group uncertainty is implemented; cross-domain contrasts remain pending. 29 targeted tests passed across evaluation, training and multi-seed helpers. Final holdout execution remains disabled, and no application model was replaced.

## Precision and holdout preparation — 3 November 2026

[Precision scenarios and holdout preparation](JOURNAL_PRECISION_AND_HOLDOUT.md) are complete. Eight new targeted tests passed. A prospective source selection retains 512 groups (1,106 crops); FaceForensics++ Deepfakes/c23 public test is the preferred fresh candidate, conditional on authorized access and media/crop audit. Public metadata yields 69 known test components after original-video linkage, with two touching other official partitions; these are not verified independent people. The user has no dataset access yet. An official request link and ready project description are documented. No new test inference occurred, no final precision guarantee is made, and the final freeze remains pending. The prospective initial primary family has 12 comparisons over reused source and one fresh external candidate; prior external datasets remain exploratory.

## Direct-download amendment — 3 November 2026

At the user's request to avoid the approval wait, [DeepfakeTIMIT + VidTIMIT](JOURNAL_OPEN_DATA_ALTERNATIVE.md) replaces FF++ as the prospective external candidate. Acquisition is complete and verified: all 320 HQ source utterances and their corresponding original center frames, grouped into 16 known subject pairs. Fixed original-guided geometry yields 300 real and 300 fake crops; 20 misaligned utterance pairs remain explicit failures, for 93.75% preparation coverage per class. All 16 groups retain usable crops. All 600 crops were reproduced pixel-for-pixel, and ten targeted preparation tests passed. This is a smaller, older benchmark with explicitly limited generalization/precision claims. The source sample and trained heads remain unchanged. No deepfake classifier inference is enabled before the final protocol freeze.
