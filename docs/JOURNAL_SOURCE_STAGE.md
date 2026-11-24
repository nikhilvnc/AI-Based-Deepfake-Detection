# Journal source-fitting stage — 3 November 2026

This implements the next source-only stage of [JOURNAL_PROTOCOL.md](JOURNAL_PROTOCOL.md). It does not evaluate a fresh holdout or install a model into the website.

## Audited manifest

The existing reviewed duplicate-family quarantine was applied to the complete source pool, preserving its original project split roles. Nine crops from six flagged source families were excluded. All 9,942 retained crops decoded and matched the stored crop geometry, including the historical thumbnail-to-320 preprocessing. Input, mask and manifest bytes are fingerprinted. This reuses the prior duplicate screen; it is not a new exhaustive perceptual audit or proof of identity independence.

| Source role | Real | Fake | Total | Known connected source groups |
| --- | ---: | ---: | ---: | ---: |
| Train | 2,969 | 3,000 | 5,969 | 2,708 |
| Development | 489 | 497 | 986 | 681 |
| Calibration | 488 | 499 | 987 | 671 |
| Previously inspected source test | 1,000 | 1,000 | 2,000 | 944 |

The source test is present only for lineage/audit purposes and is excluded from this stage's feature extraction and fitting. Unknown identity metadata remains a limitation. The original dataset files and historical reports were preserved.

- [New source manifest](../data/research/journal-source-v1/manifest.csv)
- [Audit and quarantined rows](../data/research/journal-source-v1/audit.json)
- [Separate calibration manifest](../data/research/journal-source-v1/calibration.csv)

## Encoders and fitting

ResNet18 and ViT-B/16 use explicit torchvision ImageNet-1K V1 weights, frozen in evaluation mode. The general-purpose ViT download is 346,328,529 bytes; its SHA-256 is `c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9`. Both official filename hash prefixes were checked and full hashes bound to the development run. The earlier deepfake-trained ViT is not substituted for this model.

Both receive the same fixed 224-pixel RGB crop canvas and ImageNet channel normalization. Their ImageNet classification heads are replaced with identity modules for 512-dimensional ResNet pooled features and 768-dimensional ViT class-token features. There is no localization loss.

Each encoder caches baseline features for the 7,942 fitting/development/calibration rows once. Six linear-head candidates per encoder cover learning rates 0.001 and 0.003 and seeds 17, 42 and 73, with the protocol's 30 epochs and class-balanced BCE. Learning-rate selection uses mean development raw-logit AUROC only. After selection, each seed's threshold is fitted on baseline calibration data. Those thresholds are not calibrated probabilities.

Feature caches, candidates and resumption are bound to source assets, initial weights, code and the development configuration. Changed assets/bindings are rejected. Partial extraction is retained on interruption. No external images are scored, no best external result is selected and no deployment accuracy claim is made.

## Execution and status

The hidden local worker completed successfully. Recorded invocation wall time was 11,337.53 seconds (about 3 hours 9 minutes); total recorded extraction wall time was 11,197.06 seconds. This includes elapsed runtime conditions and is not a controlled CPU latency measurement. The authoritative [status record](../output/research/journal-source-v1-20261103/status.json) reports `source_fitting_completed`. Its [development freeze](../output/research/journal-source-v1-20261103/development-freeze.json) binds source fitting only; the final journal evaluation remains unfrozen.

Cold-batch feasibility checks used 16 real development crops. They returned finite features of the expected dimensions. Observed forward time was about 0.60 seconds for ResNet18 and 3.64 seconds for ViT-B/16, projecting about 35 minutes of total forward computation before overhead. These are rough feasibility estimates, not warm-up-controlled publication latency. Actual runtime may differ.

The six-hour feature-extraction cap is shared across both encoders. The runner checks projected cache/temporary-file growth against the 2 GB stage budget. Run only one worker; the exclusive lock prevents duplicates. After an interruption, verify that its process has exited before removing a stale lock. Resume with unchanged files:

```powershell
.\.venv\Scripts\python.exe scripts/run_journal_source.py --execute
```

Do not rerun source preparation into the same directory. It refuses to overwrite an existing preparation. To check feasibility only on the same frozen source inputs:

```powershell
.\.venv\Scripts\python.exe scripts/run_journal_source.py
```

The worker wrote [report.md](../output/research/journal-source-v1-20261103/report.md), [selected-models.json](../output/research/journal-source-v1-20261103/selected-models.json), each configuration's `heads/selection.json`, raw development/calibration predictions and head checkpoints under `output/research/journal-source-v1-20261103/`. Mean selected development AUROC was 0.9374 for ResNet18 and 0.9541 for ViT-B/16; both selected learning rate 0.003. Three separately fitted heads and calibration thresholds are retained per encoder. These are model-selection measurements, not final test accuracy or external generalization. No detector was installed into the application.

## Validation and remaining work

20 targeted tests passed across the journal evaluation and training helpers, including an end-to-end worker fixture. They cover raw-logit ranking, deterministic degradation, group pairing, quarantine propagation, normalization, reproducible head fitting, cache resumption, changed assets/bindings, test exclusion and calibration-independent model selection. Real-data encoder checks passed separately. Test fixtures do not estimate detector accuracy.

The subsequent [development degradation check](JOURNAL_DEVELOPMENT_MATRIX.md) completed all 12 conditions and implemented multiple-seed paired group uncertainty. Remaining: group-based precision planning, the full final evaluation runner and cross-domain contrasts, controlled CPU timing, independent holdout selection and final run freeze. The ITT 2025 full text and eventual journal fit also remain unresolved.
