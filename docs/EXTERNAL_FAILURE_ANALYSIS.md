# External failure investigation — 1 November 2026

The frozen adapter achieved 99.40% raw accuracy on the OpenForensics subset but 50.00% on the 1,000-image Swappir GPEN LFW/SimSwap subset. It missed every fake. The original external benchmark, checkpoint, calibration and reliability coefficients have been preserved.

## Checks completed

| Check | Observation | Interpretation |
| --- | --- | --- |
| Manifest and feature alignment | All recorded source/external feature paths, labels and image hashes matched their manifests | No mismatch found in stored inputs and labels; this does not independently certify publisher annotations |
| Fresh inference | Recomputed 64 samples: 16 real and 16 fake from each domain; maximum saved-score difference 0.0000002683 | Saved predictions reproduce within floating-point tolerance |
| Official preprocessing | Maximum pixel-tensor difference was exactly zero on the 64 samples | Research normalization/resizing matches the installed official ViT processor |
| Original classifier control | 50% accuracy on the same 32 external samples, predicting all real | The observed failure is not confined to the newly trained adapter; this is a small diagnostic, not full original-model benchmarking |
| Framing diagnostic | Largest Haar face detected in 32/32 external samples; fixed 15% margin; accuracy remained 50%, all real | Simple face cropping did not resolve this subset's failure; detector/target alignment is not ground truth |
| Frozen artifacts | Checkpoint, fitted-policy and source-feature fingerprints unchanged | No retraining, external calibration or threshold adjustment occurred |

Samples were the first 16 per class in the existing test manifest order, without selecting by scores. These are post-test diagnostics, not new untouched test results. The contact sheet shows actual decoded images from both domains; inputs are not blank or visibly corrupt. External images often contain more context and multiple faces, but the cropping check does not establish framing as the cause.

## Score and reliability behavior

- 996/1,000 external fake probabilities are below 0.000001. The median is approximately 3.34e-16, with a maximum of 0.0521. Both classes receive near-zero manipulation scores.
- The existing calibrator clips probabilities at 0.000001 before taking logits. This collapses 996 scores to one input value, explaining why raw AUROC 0.4627 becomes 0.5020 after calibration. It does not explain away the raw detector's failure. Preserve raw ranking metrics; future calibration work should retain model logits and be fitted on development/calibration data only.
- Reliability is also overconfident: estimated correctness ranges from 50.16% to 98.32%, with a median of 96.76%, despite 50% actual accuracy. Its frozen acceptance cutoff is only 1.61%, so every external sample is accepted.
- The external `face_size` feature is 500 for every image, about 6.09 development standard deviations above its fitted mean. This feature currently measures input-image dimensions, not verified face dimensions; that distinction matters when applying a crop-trained model to portraits. Its contribution actually lowers reliability here, so it is not evidence that this feature alone causes the failure.
- No external sample has valid thresholded evidence-map alignment across probes. Missing evidence and near-zero prediction disagreement are compatible with confident errors; stability is not correctness.
- Reliability logits do not hit their numerical clipping limit. The acceptance failure cannot be attributed to that limit.

These observations support a domain-generalization failure of the current detector and reliability policy. They do not isolate whether generator differences, GPEN processing, dataset shortcuts, pretraining limitations or other factors dominate. Both Swappir classes are GPEN-enhanced, so enhancement alone is not the binary class label. Original pretraining overlap and near duplicates remain unknown.

## Next experiment requirements

Follow-up completed: the [ImageNet-pretrained ResNet18 control](RESNET_CONTROL.md) achieved 99.05% source-test accuracy but only 50.00% on the same external subset, again missing all fakes. The general-purpose pretrained-control requirement below has now been implemented for one architecture and seed; training diversity and a new external holdout remain outstanding.

1. Use a clean general-purpose pretrained control with recorded provenance; compare it with the existing deepfake-pretrained encoder under a declared protocol.
2. Expand training/development across distinct manipulation families and image-processing conditions. Use consistent face preparation and source/identity grouping. Do not reuse this inspected Swappir subset as an untouched final test.
3. Define rejection for unsupported input domains and validate it on separate development data. Do not choose a rejection cutoff merely to hide these observed test errors. The original acceptance policy must remain reported as failing externally.
4. Save raw classification logits for future calibrators to avoid losing ranking through probability clipping. Do not silently rewrite completed experiment results.
5. Reserve another untouched external set and multiple seeds before claiming improvement. The application should not adopt this research checkpoint on the strength of its within-dataset accuracy.

## Reproduce and inspect

```powershell
.\.venv\Scripts\python.exe scripts/diagnose_external.py
.\.venv\Scripts\python.exe scripts/diagnose_external_crops.py
```

Artifacts live in `output/research/external-diagnostics-20261101/`: `diagnostics.json`, `crop-diagnostics.json`, and `input-contact-sheet.jpg`. Scripts perform inference and write separate diagnostics only. No additional datasets were downloaded.
