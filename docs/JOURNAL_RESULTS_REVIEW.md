# Journal results review — 4 November 2026

The frozen RQ1/RQ2 evaluation is complete and independently checked. The findings demonstrate a large transfer failure for these detector configurations and dataset-dependent responses to controlled processing. They do not demonstrate improved general detection accuracy or establish architectural novelty.

The run completed all 3,492 model/image entries and 125,712 score-or-failure records in 103.66 minutes, including final statistical reporting. Inference reached completion at 103.12 minutes, within the frozen two-hour cap. No model, threshold or website setting was changed from these results.

## RQ1: how do configurations perform across domains?

Values below are means across three separately fitted linear heads. AUROC measures score ranking; balanced accuracy and fake recall use each head's unchanged source-calibration threshold.

| Configuration | Source baseline AUROC | Source balanced accuracy | External baseline AUROC | External balanced accuracy | External fake recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen ResNet18 + linear head | 0.9409 | 85.48% | 0.4277 | 50.00% | 0.00% |
| Frozen ViT-B16 + linear head | 0.9723 | 90.66% | 0.4491 | 50.00% | 0.00% |

Both configurations predicted every successfully prepared external baseline crop as real, across all three seeds. Each head therefore has TP=0, FN=300, TN=300 and FP=0 externally. Zero false positives here accompanies complete failure to detect labeled fakes; it is not evidence of a useful operating point.

The source subset contains 1,106 crops from 512 known source groups and was historically inspected. The independently sourced external subset contains 640 eligible records from 16 subject-pair groups, with 600 usable crops. Forty alignment failures are preserved, yielding 93.75% preparation coverage per class. The classifier failure is measured on the usable crops; preparation failures are reported separately.

Pointwise group-bootstrap baseline AUROC intervals are [0.9279, 0.9531] and [0.9639, 0.9800] on source data, versus [0.3637, 0.4831] and [0.3954, 0.4984] externally, respectively. These estimates are conditional on the fitted heads and available known groups. They do not resolve unknown source identities, pretraining overlap or representativeness of other generators. Degenerate external recall/FPR intervals reflect the observed all-real decisions and do not prove population certainty.

## RQ2: what changes under JPEG, resizing and blur?

All six primary source-domain changes are negative, with their Bonferroni-adjusted intervals below zero:

| Processing condition | ResNet18 source AUROC change | ViT-B16 source AUROC change |
| --- | ---: | ---: |
| JPEG quality 50 | -0.0402 | -0.0218 |
| Resize to 50%, then restore | -0.0473 | -0.0481 |
| Gaussian blur radius 1 pixel | -0.0444 | -0.0417 |

The external response differs. ResNet18's three primary adjusted intervals all include zero. ViT's external AUROC increases by 0.1301 under 50% resizing, with adjusted interval [0.0852, 0.1770], and by 0.1099 under radius-1 blur, with interval [0.0740, 0.1520]. Its JPEG-50 interval includes zero. The 12-comparison family and 2,000 paired connected-group draws were fixed before inference; seed variability is reported separately.

The external ranking improvements under resizing and blur do **not** restore detection at the frozen operating point: ViT fake recall remains zero for these conditions. A positive AUROC change from a poor baseline should not be described as robust or deployment-ready detection. Different image content, manipulation, encoding and crop histories prevent attributing the sign reversal solely to a causal effect of domain shift.

All severity levels, the combined resize/JPEG condition, class metrics, seed variability, paired intervals and descriptive external-minus-source contrasts are available in the generated results package. The severity plots display seed ranges, not confidence bands.

## Verification and reproducibility

- The final freeze and original reports/checkpoints remain intact. All bound code, artifacts and input bytes passed validation.
- All 3,492 prediction files passed grid, provenance, raw-logit and failure checks. There are 122,832 finite scores and 2,880 explicit failure records, corresponding only to the 40 preparation failures expanded across configurations, conditions and seeds.
- An independent pairwise-concordance metric implementation reproduced all 144 absolute metric tables. A histogram-weighted bootstrap independently reproduced all 12 primary paired intervals, to absolute tolerance 1e-10.
- Five new verification tests passed. The earlier 33 final/precision/multi-seed tests and the 432-logit development regression check remain recorded. Baseline and cross-domain interval implementations have synthetic coverage; their intervals were not independently recomputed in this final artifact audit.
- CPU timing remains a separate warm-up-controlled development measurement. Score-only batch-one medians were 44.8 ms for ResNet18 and 266.9 ms for ViT, each sharing its encoder across three fitted heads. These timings exclude loading, decoding and explanations.

## Manuscript scope and next work

Use the paper to report configuration transfer failure, paired processing effects, the distinction between ranking and fixed-threshold detection, coverage, seed variation and measured CPU cost. Do not claim universal detection, a causal architecture advantage, an accuracy improvement or a novel detector. This external dataset is now inspected and cannot become a fresh holdout again after tuning.

The next work is to draft the methods, results and discussion from these fixed artifacts, complete the closest-paper comparison and select a journal that accepts the bounded empirical contribution. Optional augmentation RQ3 remains deferred. No extra model training, threshold tuning, UI expansion or deployment is required to report the completed RQ1/RQ2 study.

## Artifact locations

- [Detailed results, tables and figures](../output/research/journal-results-20261104/results.md)
- [Independent verification](../output/research/journal-final-verification-20261104/verification.json)
- [Original final metrics](../output/research/journal-final-v1-20261104/metrics.json)
- [Frozen protocol](../output/research/journal-final-v1-20261104/final-freeze.json)
- [Final execution status](../output/research/journal-final-v1-20261104/status.json)
- [Methods and resource decisions](JOURNAL_FINAL_EVALUATION.md)
