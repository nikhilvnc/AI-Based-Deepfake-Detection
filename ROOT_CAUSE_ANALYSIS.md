# Root-cause analysis

1 November 2026. Findings distinguish observed behavior from causal hypotheses. **A cross-domain ranking failure and unreliable acceptance are established; a single causal mechanism is not.** Ordinary training overfit alone has not been proven.

## Evidence ledger

| Classification | Finding | Evidence and scope |
| --- | --- | --- |
| Confirmed implementation defect | Composite checkpoint source IDs bypass overlap rejection | Strict expected-failure test: train `a|b`, evaluation `b|c`, unknown identity. Whole-string comparison misses shared source `b`. Not implicated in current single-source OpenForensics training. |
| Confirmed numerical limitation | Clipping probabilities before reconstructing logits destroys ranking | Synthetic perfectly ordered tiny scores lose AUC 1.0 to 0.5 after clipping. ViT external: 996/1,000 below 1e-6; raw/calibrated AUC 0.4627/0.5020. This cannot explain ResNet raw AUC 0.4878. |
| Experimentally supported explanation | Learned representation does not separate this external real/fake domain | Both trained models predict all external examples real; AUC/AP near chance. ResNet 64-image diagnostic: standardized class-centroid distance 40.08 in source dev versus 1.17 externally. Descriptive, small-sample representation evidence, not proof of a specific shortcut. |
| Experimentally supported explanation | Source-only correctness policy confidently accepts shifted errors | Both accept all 1,000 external rows with 50% error. ViT reliability median 96.76%, versus 50% actual accuracy; fixed cutoff 1.61%. No OOD gate exists. |
| Experimentally supported explanation | Dev/calibration filename grouping misses related imagery | 63-bit pHash distance <=4 across 10,951 images yielded four candidate pairs. Three dev/calibration pairs show strongly matching scene content on visual review, including two fake/real pairs. Their source IDs differ. True family/identity metadata remains unverified. |
| Plausible, unverified | Dataset/manipulation-specific shortcuts | Source PNG face crops and external GPEN/SimSwap JPEG portraits have different context, frequency/quality and generation history. Correlation and failures across two backbones support concern, not causal attribution. |
| Plausible, unverified | Localization task encourages source-specific signals | Face-region masks supervise a coarse task with equal-weight BCE/Dice; no classification-only ablation or separate loss logs exist. |
| Plausible, unverified | BatchNorm statistics or update policy contributes | ResNet BN buffers are finite and unchanged in eval; stale source-domain statistics under shift remain possible. ViT has no corresponding BN mechanism yet also fails, so BN cannot be the sole shared cause. |
| Ruled out within checked scope | Label reversal, RGB/BGR confusion, wrong fake score direction | Training label fake=1; research sigmoid; app fake softmax index 1. Known-color tensor and known-logit tests pass. Direct and decoded opaque RGB tensors agree. Official ViT processor comparison is exactly equal on 64 prior samples; ResNet normalization/gradient/round-trip tests pass. |
| Ruled out within checked scope | Blank/corrupted prepared files or missing feature rows | All 10,951 images decoded; manifests validate; original external features contain 1,000 unique predictions. 64 prior ViT reruns reproduce scores to <=2.69e-7. No decoded-pixel duplicates found. |
| Ruled out as sufficient remedy | Ordinary fixed-threshold adjustment, backbone replacement, simple cropping or current probes | Raw external AUC is near chance. ImageNet ResNet and ViT make identical binary errors. Previous 32-image ViT crop diagnostic remains 50%. New ResNet JPEG75/JPEG50/half-resolution/blur0.7 diagnostic remains 50% and zero fake recall for every view. |

“Ruled out” is limited to these implementations and samples. It does not certify every future codec, data export, checkpoint or possible transformation. No threshold was optimized on external labels.

## Domain measurements

Computed from all source and external prepared images; sharpness/noise/frequency measured after the same 128-square diagnostic resize, not the model input. Values below are test-split medians.

| Measure | OpenForensics real | OpenForensics fake | Swappir real | Swappir fake |
| --- | ---: | ---: | ---: | ---: |
| Image width | 160 | 202 | 500 | 500 |
| Image height | 196 | 230 | 500 | 500 |
| Grayscale brightness | 103.29 | 106.18 | 100.05 | 99.05 |
| Laplacian variance | 302.15 | 305.25 | 825.63 | 803.85 |
| High-frequency power fraction | .01273 | .01340 | .01856 | .01819 |
| Blur-residual standard deviation | 3.90 | 3.88 | 6.46 | 6.35 |

Color means and per-split quantiles are in `domain-profile.json`. Source crops are PNG; external images are JPEG with identical recorded quantization-table means (7.2422) across both classes. Do not translate this number to an exact JPEG quality setting: quantization choices and prior re-encoding history are not uniquely recoverable. Residuals include edges/texture and are not calibrated sensor-noise estimates.

In the fixed 32/source-dev + 32/external ResNet diagnostic, Haar found faces in 28/32 source and 32/32 external images. Median detected face-area/frame ratio was 0.499 versus 0.215. This supports a framing shift, but detector errors/selection bias remain and the prior crop diagnostic did not fix detection. Pose, alignment and occlusion are not independently annotated; no quantitative ground-truth claims about them are made.

## Split and overlap review

No exact file duplicates pass the manifest validator; no decoded-pixel duplicates appeared in the expanded audit. A perceptual screen is stronger than byte hashing but incomplete. Of four candidates at Hamming <=4, the train/test pair was **not visually confirmed** as related content; it is a useful example of a false-positive candidate, not evidence of train/test leakage. The other three dev/calibration pairs have strong visual near-duplicate evidence:

- `Val-7257-15240.png` / `Val-2975-6279.png` (distance 2).
- `Val-3525-7441.png` / `Val-633-1319.png` (distance 0).
- `Val-6611-13888.png` / `Val-2569-5421.png` (distance 0).

See `all-near-duplicate-candidates.jpg`. No biometric identification was performed. Source-family relationships require annotation/original-source review. The three pairs are reason to quarantine families in a new protocol and expand screening, not to claim all source test accuracy is explained by leakage. Known Swappir donor/target identities form 223 connected groups; unknown OpenForensics identities prevent a complete cross-dataset identity audit.

## Model behavior and uncertainty

The ResNet audit used 16/class source-development images and 16/class already-inspected external images, original plus four existing probes, with no optimizer and no BN updates. Source diagnostic accuracy was 96.875% under every view; external accuracy was 50%, fake recall 0% under every view. Source and external class-centroid distances use feature-wise scaling fitted only on the 32 source examples. They are not a validated distance threshold. Median distance to the source center was similar (22.28 source versus 23.41 external), cautioning against assuming a simple radial OOD gate will work.

ViT tail clipping explains altered calibrated ranks, not the original failure. Calibration also worsens source ECE for ViT (.0043 to .0618) and ResNet (.0097 to .0611). The regularized logistic fitter is not a guaranteed improvement and should be compared with raw-logit temperature scaling on designated calibration/development data. Calibration addresses probability mapping, not poor class ranking or unsupported domains.

Current source bootstrap accuracy intervals and the external [50%,50%] interval are conditional on the observed clusters. Every external connected component contains balanced real/fake pairs and the model predicts all real, so cluster resampling remains exactly 50%. This degenerate interval is not certainty about future deployment performance.

Training logs cannot reveal per-epoch dev overfit, loss competition or historical gradient instability: only combined training loss/accuracy were saved. Existing gradient tests verify propagation, not the absence of instability during the original run. Existing app Grad-CAM/occlusion and research masks are not causal proof; no new heatmap-based causal conclusion is asserted.

## Reproduce

Run the audit commands in `PROJECT_AUDIT.md`. Inputs, code fingerprints, metrics, reliability diagrams, domain profiles, pHash screen, diagnostic embeddings and model response rows are saved separately under `output/research/generalization-audit-20261101/`. Existing `external-diagnostics-20261101/` supplies official-processor, fresh-score and original-classifier/crop checks. No old evaluation has been replaced.
