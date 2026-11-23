# Project scope and working instructions

The user adopted `docs/JOURNAL_SCOPE_REVIEW.md` as the governing research scope on 3 November 2026. Read it before research or feature work. Follow later explicit user instructions if they change this scope. `docs/JOURNAL_ALIGNMENT.md` records the implementation priorities and gaps; older improvement proposals and application roadmaps are historical where they conflict with this scope.

## Purpose

Study how JPEG compression, resizing and blur change selected facial deepfake detectors' performance on familiar and unfamiliar datasets. This is a controlled empirical still-image study, not a promise of a novel architecture, improved accuracy, universal detection or journal acceptance.

## Work selection

- Implement components needed for RQ1 (detector configurations across domains), RQ2 (paired degradation effects), reproducibility, statistics, or measured CPU cost.
- RQ3 is an optional, matched class-balanced augmentation extension of an inspected pilot. Do not automatically expand the main study to include it.
- Keep existing application features operational. Video, audio, whole-scene AI generation, animal detection, identity verification, adversarial defenses and exact manipulation localization are outside the central study; do not expand them as journal work.
- Treat Grad-CAM and UI screenshots as supplementary illustrations. They are not evidence of accuracy, manipulation masks or causal explanations.
- Do not add learned fusion, confidence/abstention research, elaborate architectures or new UI features solely because older plans recommended them. Tie any new work to the adopted questions.

## Experimental requirements

- Preserve original checkpoints, frozen protocols and historical reports. Put corrected reanalyses in new, clearly identified artifacts.
- Use consistently audited manifests; group connected source/donor/target identities and all derived images. Record unknown identities, pretraining overlap and incomplete duplicate screening.
- Distinguish inspected exploratory datasets from a fresh final holdout. Freeze the protocol before fresh holdout inference; never tune on final-test results.
- Freeze crop coordinates before processing in the main detector-only study. A live face-detection experiment, if required, must be separate and report failures and class-specific coverage.
- Document initialization, losses, crop preparation and model-selection budgets. Match supervision, or explicitly characterize comparisons as detector configurations rather than causal architecture comparisons.
- Save actual raw logits and use them for primary AUROC. Do not reconstruct them from clipped probabilities. Keep probability calibration metrics separate from raw-score ranking metrics.
- Apply identical processing recipes to real and fake images; record codec, interpolation, crop order, resolution, blur units and lineage. Derivatives are not independent samples.
- Report balanced accuracy, fake recall, false-positive rate, AP with prevalence, confusion matrices, coverage and failures. Freeze the threshold-selection rule using source development/calibration data.
- Keep all processing conditions paired during connected-group bootstrap. Report seed variability separately; do not count seeds or derivatives as independent observations.
- Measure score-only CPU latency separately from model loading and optional explanations/probes; record hardware, threads, batch size, warm-up and repetitions.
- Treat the review's candidate processing levels and seed counts as proposed design choices, not an already frozen protocol or completed evidence.

Before substantial new experiments, close the protocol choices and record their rationale. This is a methodological sequencing requirement, not a new blanket permission or approval requirement.
