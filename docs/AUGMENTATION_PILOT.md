# Approved augmentation pilot — 2026-11-02

The user approved the safeguards and two-arm pilot. Artifacts are isolated in `output/research/augmentation-pilot-v2-20261102/`. Read `status.json` for the live state; `execution.log` records training and extraction; `results.json` and `report.md` are produced only after evaluation finishes.

Both ResNet18 arms start from the same local ImageNet weights and use the same 2,000 training crops (1,000 per class), row ordering, seed 42, three epochs, batch size 16, learning rate 0.0001 and four CPU threads. Arm A uses the existing fixed probes; arm B uses the approved mild random augmentations. The development panel contains 200 balanced crops. Source calibration contains 987 crops. Swappir's 1,000 crops are exploratory external evaluation only; source test crops are excluded.

The three visually supported cross-split source pairs were checked against cached original image bytes. All nine crops belonging to their six source families are quarantined in the new manifest. Original manifests and assets remain intact. Unknown source identities still prevent a claim of proven identity separation.

The frozen protocol records code, manifest, asset and initial-weight hashes. Extraction checks composite source overlap and cached row completeness, and saves raw logits. Epoch checkpoints include optimizer and RNG states; resume rejects changed masks or images. Calibration and recipe selection exclude external labels.

The worker enforces a persistent 90-minute deadline and a 1 GB output budget, reserving space for an atomic checkpoint write. It runs training A, training B, extraction A, extraction B and evaluation sequentially. If interrupted by the budget, the last complete epochs and saved feature batches remain available; restarting does not reset the deadline.

Validation: 80 tests passed, with one existing upstream deprecation warning. A synthetic real-ResNet smoke test confirmed exact resumed weights, finite inference and batch-16 backward execution; peak working set was 1,053,396,992 bytes. This is plumbing validation, not model accuracy evidence.

Success requires at least 0.02 corrupted-development balanced-accuracy improvement, no more than 0.02 clean fake-recall loss, and a positive lower bound on the paired clustered correctness confidence interval. External results remain exploratory because Swappir has already been inspected. The application detector is unchanged. No accuracy improvement is claimed before the resulting report is available.
