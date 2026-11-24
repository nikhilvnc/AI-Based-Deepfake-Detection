# VeriTrace: efficient, evidence-guided image authenticity screening

Reassessment and implementation: 2 November 2026.

## Recommended BTech project

**Proposed title:** Budget-Aware Evidence Auditing for AI-Generated Image and Facial Deepfake Detection.

Build a usable screening platform first, then investigate whether a targeted explanation audit helps identify mistakes at lower inference cost. The platform uses pretrained classifiers; it does not claim a newly invented backbone. Journal novelty, improved detection accuracy and publication acceptance are not established by this implementation.

## What now works

| Requirement | Implementation | Limit |
| --- | --- | --- |
| Uploaded AI images | Separate whole-image SigLIP classifier; no face required | Generalization to current generators is unvalidated |
| Facial deepfakes | Existing ViT on up to four frontal face crops | Small/profile faces can be missed; known external failures |
| Practical website | React + FastAPI; local CPU; persistent history; PDF/JSON | Local application, not internet-hosted infrastructure |
| Risk scores | Actual AI/fake-class outputs displayed on a 0-100 scale | Uncalibrated model signals, not authenticity probabilities |
| Confidence | Explicit calibration status and processing-sensitivity range | No invented confidence percentage; calibration remains research work |
| Visual explanation | Whole-image occlusion; face occlusion and Grad-CAM | Attribution shows model influence, not verified altered pixels |
| Real-world sensitivity | JPEG 75/50, half-size restoration, blur | Diagnostic probes do not themselves improve classification accuracy |
| Efficient research feature | Optional attribution on the largest score-shift probe | Value versus all-probe audit must be measured |
| Evaluation | Existing experiments exposed in research page; new whole-image evaluator | Old training results are not metrics for live classifiers |

The two image modes address different tasks. A portrait can be fully AI-generated or have a localized face swap; run the corresponding mode. Scores are not averaged across these distinct models. Video retains the existing facial-frame analysis and optional full stability check; the new targeted whole-image policy is for still images.

## Architecture

Upload -> content validation / orientation normalization -> selected analysis mode -> classifier -> attribution -> four score probes -> optional targeted evidence audit -> score + interpretation + diagnostics -> local history / report.

- Whole-image model: [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector), pinned revision `60e82406916921b823616bee33397baab38af3f0`, SigLIP image classifier. Label 0 = AI; label 1 = human. Public Apache-2.0 model card includes user reports of overfitting. The publisher's evaluation accuracy is not our measured accuracy.
- Facial model: [dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection), existing pinned revision. Label 0 = real; label 1 = fake. Both mappings are checked before inference.
- No remote inference, synthetic fallback scores, paid API, GPU requirement or retraining needed to run the website. Setup downloads the general checkpoint (371,567,992 bytes) once and verifies its Hub SHA-256. All inference thereafter uses local files and safetensors.
- Whole-image analysis resizes once to 224 x 224. Its probes and occlusion maps use this same coordinate system. Original-resolution degradation is a distinct evaluation condition and must not be conflated with these input-level probes.
- One CPU job worker bounds concurrent inference. The classifiers load lazily. Up to two queued/running jobs are admitted. Existing input and local-history caps remain.

## Implemented research hypothesis

Given original score p0 and four transformed scores p1...p4, choose j = argmax |pj - p0|. Compare positive occlusion maps for the original and transformation j. Log the map cosine, score shifts, diagnostic threshold flips, missing-map state and compute cost. Negligible positive support returns an unavailable map comparison rather than a fabricated zero or perfect match.

The platform does not treat high agreement as evidence that a prediction is correct. Its review priority uses declared heuristics: any class flip at diagnostic threshold .5, >=15-point score shift, or original output in [.35,.65]. These are engineering flags, not validated confidence thresholds. The base score and verdict are unchanged by them.

The targeted map policy requires four extra score views plus 17 views for one occlusion map (21 additional views). Auditing all four maps requires 68 views with the existing implementation. This is a reduction of 47 model views, about 69% for the optional diagnostic portion, **not a measured 69% latency reduction**. Batch size, loading and fixed costs affect runtime. Base scoring and the original map cost are excluded from this comparison. With no targeted audit, the new whole-image path uses 22 forward views: original score + 17 original attribution views + 4 probes. With the audit it uses 39. These totals include the current occlusion implementation's repeated baseline.

**Primary hypothesis:** at matched accepted coverage and CPU budget, worst-shift attribution provides additional error-ranking information beyond raw confidence and score disagreement.

**Failure condition:** if targeted attribution adds no external predictive value, or its map is consistently missing, do not claim a detection improvement. Publishable negative-result analysis would still require adequate sample size and a substantive contribution.

## What is already known from this workspace

The multi-method ResNet18 experiment completed, rather than remaining pending:

| Evaluation | N | Balanced accuracy | AUROC | Fake recall |
| --- | ---: | ---: | ---: | ---: |
| OpenForensics development | 200 | 92.5% | .9798 | 94% |
| SimSwap development | 200 | 79.0% | .9084 | 64% |
| Roop development | 40 | 57.5% | .4900 | 25% |
| Separate-publisher HiDF | 100 | 45.0% | .3308 | 4% |

Source: `output/research/multimethod-20261102/results.json`. HiDF has 50 source groups; unknown cross-dataset identity/pretraining overlap remains. These results explain why that research checkpoint is not integrated as an improved detector. They do not evaluate the new whole-image pretrained model or establish that its training data are independent of these sets.

## Journal evaluation plan

1. Keep fully synthesized images and localized facial manipulation as separate tasks and report each independently. Use real images matched in content and processing to each fake source.
2. Group source images, identities, donors, targets, video frames and transformations before splitting. Connected donors/targets must not cross partitions. Audit exact and perceptual duplicates. Unknown pretraining overlap must be disclosed.
3. Reserve train/development, independent calibration, internal test and untouched external generator/dataset partitions. Do not keep tuning on the repeatedly inspected Swappir/Roop/HiDF subsets; these are now exploratory data.
4. Freeze model versions, thresholds, transformation parameters and compute budget before external testing. Fit temperature scaling or another justified calibration method only on the calibration partition. Confidence availability in the app requires a separately implemented and validated policy artifact; it is not enabled automatically by an evaluation run.
5. Compare: raw score; confidence + quality; score-probe disagreement; confidence + probes + worst-shift map; full four-map audit. Use the same reliability estimator and groups to isolate the map allocation policy. Include random-probe selection as a matched-cost control.
6. Report AUROC/AP, balanced accuracy, fake recall, false-positive rate, Brier score, ECE and reliability plots; error versus coverage for abstention; coverage of supported inputs; p50/p95 latency and memory. Bootstrap by source group, not independent frames. Use multiple seeds if fitting a reliability model.
7. Evaluate original-resolution JPEG, resizing and blur, including unseen severities; distinguish these from the fixed model-input probes. Add screenshots and social-platform recompression only when their data and processing can be documented. No robustness claim follows from the presence of a checkbox.

## Prior work and novelty boundary

- [Ojha et al., CVPR 2023, Towards Universal Fake Image Detectors](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html): pretrained representation generalization is established prior work.
- [Think Twice Before Adaptation, IJCAI 2025](https://ijcai.org/proceedings/2025/854): uncertainty and test-time adaptation already appear in deepfake research. This implementation does not adapt model weights at inference time.
- [Existing local literature audit](LITERATURE_AUDIT.md): records direct prior work in calibration and multi-view evidential learning. A systematic comparison with recent papers is still required before asserting novelty.

The candidate contribution is the **specific budgeted evidence-selection policy, its controlled ablations and external error-detection evaluation**. A website, two models, a heatmap or a new acronym alone is not a research contribution.

## Reference website assessment

[TruthScan](https://truthscan.com/deepfake-detector) informed the upload/result/report workflow. [DeepfakeDetection.io](https://deepfakedetection.io/) informed the simple upload-and-score presentation. [Facia](https://facia.ai/features/deepfake-detection/) distinguishes AI-image and facial/video use cases. These are product pages, not reproducible evidence of superiority; their accuracy/latency claims were not adopted.

## Run and evaluate

Double-click `Start VeriTrace.cmd`, then open http://127.0.0.1:8000. Select AI-generated image for whole scenes or Facial deepfake for portraits. Four score probes run automatically for still images. The optional targeted map audit is available in whole-image mode. Review heatmaps and download reports; reopen them in Analysis history.

On a fresh installation, run both `scripts/download_model.py` and `scripts/download_general_model.py`. Rebuild the frontend with `npm ci` and `npm run build` inside `frontend`.

For a labeled whole-image manifest using `path,label,split,source_id` (real/fake and dev/test), use:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_general.py data/my-manifest.csv --output output/research/general-evaluation.json
```

This command uses the existing source/duplicate guard, reports original and four probe conditions, preserves failures in coverage, and records latency. It does not fit calibration, enable verdicts or establish novelty. The existing research reliability modules support a subsequent controlled fitting study.

## Completion boundary

The website and targeted audit are implemented. Robust generalization, calibrated confidence, a novel scientific result and journal readiness remain unproven. They cannot be supplied honestly by relabeling a raw softmax score, hiding failed external tests or changing the threshold on the test set. The efficient next scientific step is a predeclared comparison of the new policy, not another long training run on the same inspected subsets.
