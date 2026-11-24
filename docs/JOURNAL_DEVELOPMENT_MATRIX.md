# Development degradation check — 3 November 2026

The source-fitting stage and a bounded development-only degradation run are complete. This checks the implementation needed by RQ1/RQ2 in [the adopted scope](JOURNAL_SCOPE_REVIEW.md). It does not constitute independent test evidence, establish improved accuracy or replace the website's detector.

## Run design and artifacts

After [source fitting](JOURNAL_SOURCE_STAGE.md), the pilot selected 32 development groups by a fixed hash ordering, retaining every crop in each selected group. Selection did not use predictions. The resulting 48 images comprise 18 real and 30 fake crops (fake prevalence 62.5%). These are known connected source groups, not proof of independent identities. Source test, calibration and external images were excluded from pilot inference.

Both frozen ImageNet encoders, ResNet18 and ViT-B/16, used their three selected classification heads (seeds 17, 42 and 73). Each image received all 12 specified conditions: baseline; JPEG 90/70/50/30; resize 75/50/25%; blur radius 0.5/1/2 pixels; and resize 50% followed by JPEG 50. Crops were fixed before processing and both classes used identical recipes. Each seed retained its source-calibration threshold.

- [Pre-inference pilot binding](../output/research/journal-development-matrix-20261103/pilot-freeze.json)
- [Measured development table](../output/research/journal-development-matrix-20261103/report.md)
- [Per-seed metrics and paired intervals](../output/research/journal-development-matrix-20261103/metrics.json)
- [Verification record](../output/research/journal-development-matrix-20261103/verification.json)
- [Completion and elapsed time](../output/research/journal-development-matrix-20261103/status.json)

Raw logits are saved in each configuration's predictions JSON beside those artifacts: 1,728 records per configuration, 3,456 total. Derivatives and training seeds are not counted as additional independent images. The observed invocation took 172.35 seconds, including 145.38 seconds recorded for transforms and inference. These are pilot elapsed times, not controlled publication latency.

## Verification and statistical implementation

The independent verification command checks source and pilot code bindings, selected head hashes, source-calibration thresholds, the complete sample/condition/seed grid, metadata and finite logits. All checks passed. Baseline logits matched the original source-stage development predictions exactly for both configurations (maximum absolute difference 0). Absolute metrics recomputed from the saved logits matched the stored metrics.

`research/journal_multiseed.py` now computes paired AUROC changes using identical connected-group bootstrap draws across fitted seeds. It reports the mean change, separate seed standard deviation, common-case class coverage, valid resample counts, pointwise intervals and family-adjusted intervals. The pilot uses 2,000 draws and a six-comparison family (three primary degradations × two configurations within this development domain). Intervals describe group uncertainty conditional on the fitted heads; they are not full training uncertainty or evidence from a fresh population. The final study's family must follow its frozen domain/comparison plan.

29 targeted tests passed across the evaluation, training and multi-seed modules (20 existing stage tests and nine new tests). They cover logit ranking, deterministic processing, source-only selection, resumption, group pairing across seeds, failure coverage and invalid-pair rejection. Real-data verification above is separate from those fixtures.

To verify the completed pilot without rerunning inference:

```powershell
.\.venv\Scripts\python.exe scripts/verify_journal_development_matrix.py
```

## Interpretation and next requirements

The small, class-imbalanced development subset was used for pipeline checking. Its metrics must not be presented as final test accuracy or as a fair estimate of cross-domain performance. Source-development data already participated in model selection. Keep this run and its binding unchanged.

Remaining journal work: group-based precision planning and an independently sourced holdout; a final evaluation runner with explicit failure/coverage handling and descriptive cross-domain contrasts; controlled CPU measurements; and a complete protocol freeze before fresh holdout inference. The closest ITT 2025 full text and target-journal fit remain unresolved. RQ3 remains deferred. Final-holdout execution remains disabled.
