# Day 4 baseline, attribution, video, and sensitivity record

Release 0.5.0 retains this baseline. Day 5 additionally composites transparent images onto white before face detection/classification, rejects inconsistent video chronology, preserves HTTP 413 for oversized multipart requests, and includes a reference checkpoint SHA-256 manifest. Opaque-image and video score semantics are unchanged.

- Model: https://huggingface.co/dima806/deepfake_vs_real_image_detection
- Immutable revision: `3dbad027299b3fd3c100a452fd7ef2549a0c54f3`.
- Architecture: ViT-base, 12 layers, 224 x 224 input. CPU FP32 inference.
- Repository declares Apache-2.0. Retain the downloaded model card. Dataset rights must be checked separately before obtaining evaluation/training data.
- Verified labels: index 0 = Real, index 1 = Fake. Runtime refuses a different mapping.
- Preprocessing: repository ViTImageProcessor, bilinear resize to 224 x 224, rescale 1/255, mean and standard deviation 0.5 per RGB channel. No guessed ImageNet normalization.
- Face detection: OpenCV bundled Haar frontal-face cascade, minNeighbors 5, detection minSize 48 px, detection resolution capped at 1280 px. This is a baseline with profile/occlusion limitations, not a state-of-the-art face detector.
- Crop: bounding box plus 15% margin, clipped to source dimensions. Up to four largest faces. This crop policy requires evaluation because input framing can shift detector performance.
- Image summary: maximum fake score across analyzed faces. This score increases sensitivity to a single suspicious face and can increase false alarms with multiple faces. It is not a calibrated whole-image probability.
- No validated decision thresholds or accuracy claims. All scored inputs return Inconclusive. Per-face and aggregate raw scores are available for development.
- Model author warns of concept drift in newer model-card text. The reported model-card accuracy is not platform accuracy and is not shown in the UI.
- Only safetensors are downloaded/loaded; no remote model code, pickle checkpoints, or remote inference.
- Quality output includes original face dimensions, raw Laplacian variance, standardized Laplacian variance at 224 square, mean grayscale brightness and extreme pixel fractions. UI flags min face dimension <96, standardized variance <50, mean brightness <45 or >210, or dark/bright fraction >0.5. Dark means grayscale <20; bright means >235. These cutoffs are explicit heuristics, not learned or validated confidence measures. No flag does not imply reliability.
- Supervised manipulation localization is not implemented. Attribution is detailed below.

## Occlusion attribution

Method reference: https://captum.ai/api/occlusion.html . Implemented directly without adding Captum as a dependency.

- Original face crop is bilinearly resized to 224 square, matching model input framing.
- Divide it into 16 non-overlapping 56-square regions. Replace each region with the per-channel rounded mean RGB of this resized crop, then apply the verified model processor.
- Store signed changes: original fake-class score minus masked fake-class score. Positive values mean removal reduced the fake score; negative values are preserved in JSON but not highlighted.
- Evaluate in batches of four, under the same model lock and inference mode as classification.
- Overlay uses positive values divided by the largest positive value per face. Upscale by nearest neighbor to preserve the actual coarse grid; no invented pixel-level boundary or smoothing. Orange alpha is 0.65 times relative strength.
- Suppress the overlay when the maximum positive drop is below 0.005 (0.5 score points). This is a display floor to avoid amplifying negligible changes, not a decision threshold.
- The explanation reports the strongest row/column (1-based) and its measured score drop. Original crop and overlay can be toggled per face.
- A genuine image can have positive attribution. A fake image can have little positive attribution. Masking can introduce out-of-distribution artifacts; this is a model response diagnostic, not causal proof or a forgery mask. Relative brightness cannot be compared across faces/images.
- No supervision, mask IoU, confidence calibration, or explanation-faithfulness claim has been established with labeled data.

## Required next validation

Collect licensed development/evaluation samples with source-disjoint splits. Measure false positives, false negatives, image-crop sensitivity, per-image latency, cross-dataset AUROC, calibration, and performance by quality. Select verdict thresholds on development data only. A successful inference smoke test establishes integration, not detector effectiveness.

## Video inference

The same image classifier is applied independently to up to four face crops at each of up to 16 uniform source-frame indices. The network has no learned temporal component. Reference decoder APIs: https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html and https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html .

- MP4 (ftyp header and actual decode); 50 MB; nominal duration <=30 seconds; <=Full HD pixels and max dimension 1920; <=120 FPS, <=3600 frames. Metadata must be finite and positive.
- Sequential decode checks each frame; only sampled frames are classified. Sample index set is unique linspace from 0 through frame_count-1, with fewer samples for clips shorter than 16 frames.
- Reject early stream termination, extra decoded frames beyond metadata, or decoded timestamps >30 seconds. This conservative policy may reject poorly exported or unusual variable-frame-rate files.
- Decoder presentation times are preferred; frame-index / nominal-FPS times are labeled as estimates when decoder timing is unavailable/non-increasing. Container duration remains an estimate.
- Each scored sample uses its maximum face fake score. Video summary = mean of scored sample values; peak is retained separately. Unsupported samples remain null, not zero. Frame coverage and samples-with-faces coverage are distinct.
- Representative frame = earliest sample attaining the maximum scored value. Attribution is generated only for its analyzed faces. Timestamps do not claim to localize manipulation start/end boundaries.
- Identities are not tracked across frames. Audio, lip synchronization, and temporal motion features are not analyzed. Video confidence and detection performance remain unvalidated.

## Optional sensitivity measurements

Opt-in per upload. Check exactly one face: the highest raw-score analyzed face in the image, or the highest-scoring analyzed face in the peak sampled video frame. Keep the detected face box fixed. JPEG quality 75 and 50% bilinear downscale/restore operate on that original crop before the checkpoint preprocessing. Recompute classification and 4 x 4 attribution under each transform.

Store original and transformed scores, signed score shifts, total score range and maximum absolute shift. Attribution alignment is cosine similarity of flattened positive 4 x 4 score-drop maps, with null returned if either map's maximum positive drop is below the same 0.005 display floor. No categorical stability threshold or correctness estimate is asserted. The measurements do not modify scores or verdicts and do not constitute robustness training, a confidence calibration, or validation of a novel method.

## Report provenance and retention

Each new analysis records its original-upload byte SHA-256, app version, model revision, creation/completion timestamps, options and results. SHA-256 is an identifier, not a signed authenticity guarantee. Completed/failed records and derived evidence are saved transactionally to local SQLite and exported on demand as PDF/JSON. No original image/video bytes are stored in history. Results from Days 1-3 that existed only in memory before the Day 4 restart are not retroactively archived.
