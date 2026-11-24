# VeriTrace: Explainable AI-Based Facial Deepfake Analysis

Technical project report - BTech prototype release 0.5.0

## Abstract

VeriTrace is a local web platform for inspecting user-uploaded facial images and short videos using a pretrained Vision Transformer. It combines face detection, verified model preprocessing, raw manipulation scores, coarse occlusion attribution, image-quality heuristics, sampled-video timelines, persistent local history and downloadable reports. An optional diagnostic compares prediction and attribution responses under JPEG compression and resizing. The implementation prioritizes transparent interpretation and reproducible records on a CPU-only laptop.

The current release is a functional integration prototype. It has not established detector accuracy, calibrated confidence, unseen-generator generalization or a novel detection method. In observed public-portrait demonstrations, encoding and resizing substantially changed model scores and produced false alarms. These failures motivate further research rather than support a claim of reliable authenticity verification.

## 1. Problem, objectives and scope

Deepfake detectors can learn dataset-specific artifacts and fail when generation methods, content or media processing change. A useful analysis platform must show both model output and its practical limits.

| Objective | Release status |
|---|---|
| Upload and inspect images/videos | Implemented locally with bounded formats, sizes and durations |
| AI-based facial manipulation scoring | Actual pretrained ViT inference on CPU |
| Explainable visual evidence | Coarse fake-class occlusion attribution, not verified localization |
| Improve robustness | Sensitivity diagnostics implemented; improved accuracy has not been demonstrated |
| Risk and confidence presentation | Raw score and limitations; calibrated confidence and verdict thresholds remain unvalidated |
| Unseen-deepfake/generalization evaluation | Image evaluation CLI provided; representative labeled studies remain pending |
| Journal research contribution | Candidate question and experimental plan; novelty not established |

Supported inputs are JPEG, PNG and WebP images up to 10 MB/20 MP, and MP4 video up to 50 MB, a nominal 30 seconds, Full HD, 120 FPS and 3600 frames. Images without a usable frontal face return Unsupported input. Audio, arbitrary synthetic scenes, identity tracking, learned motion analysis, exact generator identification and forensic certification are outside the release scope.

## 2. System architecture

```mermaid
flowchart TD
    A[React upload interface] --> B[FastAPI content and limit checks]
    B --> C[Single CPU analysis worker]
    C --> D{Image or video}
    D -->|Image| E[Orientation and transparency normalization]
    D -->|Video| F[Bounded sequential decode / 16 uniform samples]
    E --> G[Frontal face detection and fixed-margin crops]
    F --> G
    G --> H[Pretrained ViT / exact repository preprocessing]
    H --> I[Per-face and per-frame raw scores]
    I --> J[Occlusion attribution / quality indicators]
    J --> K[Optional compression and resizing diagnostics]
    K --> L[Local SQLite result and evidence storage]
    L --> M[Dashboard / timeline / history / PDF and JSON]
```

The React interface is compiled with Vite and served by FastAPI. Requests receive an analysis ID and are polled until completion/failure. A single worker bounds simultaneous CPU inference. Videos are temporarily stored locally for decoding and deleted after processing or failure; matching interrupted-job files are removed at startup. Terminal results and derived images are persisted transactionally in SQLite. Original upload bytes are not stored in history.

## 3. Detection method

The checkpoint is `dima806/deepfake_vs_real_image_detection`, pinned to immutable revision `3dbad027299b3fd3c100a452fd7ef2549a0c54f3`. The repository declares Apache-2.0 and uses a ViT-base image classifier. Labels are checked at runtime: index 0 is Real and index 1 is Fake. Only safetensors weights are loaded, without remote model code.

The model processor resizes RGB crops bilinearly to 224 square, rescales by 1/255 and normalizes each channel with mean and standard deviation 0.5. Transparent inputs are composited on white before analysis so hidden RGB pixels are not interpreted as visible evidence. Frontal faces are located with OpenCV's bundled Haar cascade; each crop receives a 15% margin. At most four largest faces are classified per image/sample.

An image summary uses the maximum fake-class score across analyzed faces. For video, each sampled frame first uses its maximum face score; the video summary is the mean over samples containing usable faces. The peak is retained separately. No-face samples remain null and are excluded from the mean. These aggregation rules are explicit baseline choices that require validation.

All scored verdicts remain Inconclusive. The application does not reinterpret softmax outputs as calibrated certainty or activate arbitrary decision thresholds.

## 4. Explainability and quality

Occlusion attribution divides a model-input crop into a 4 x 4 grid. Each region is replaced with the crop's mean RGB value, then reclassified. The signed score change is:

`delta(region) = fake_score(original) - fake_score(masked_region)`

Positive changes are visualized in orange, normalized within the same face. The grid is enlarged with nearest-neighbor interpolation rather than inventing pixel-level boundaries. If all positive effects are below a 0.005 score display floor, the overlay remains blank. Negative effects are retained in JSON but not highlighted. These maps show model sensitivity; masking can introduce its own artifacts and does not prove manipulation.

Quality indicators include original face dimensions, Laplacian variance on a 224-square crop, mean brightness and extreme dark/bright pixel fractions. Thresholds are documented heuristics, not validated reliability or demographic fairness measures.

## 5. Video analysis

The decoder checks container/header, finite timing/dimensions, nominal limits, actual frame decoding and stream-count consistency. Up to 16 unique frame indices are sampled uniformly from first to last. Decoder timestamps are preferred; nominal-FPS estimates are labeled. Inconsistent chronology is rejected instead of displayed as a valid timeline.

The interface shows classified-frame coverage, samples containing faces, per-sample scores, no-face gaps, highest-scoring review timestamps and a selected-frame preview with face boxes. Selecting a timestamp seeks original local playback while that file remains selected. Archived records preserve sampled frames but not the original video. Occlusion attribution is computed only for analyzed faces in the peak sampled frame.

Sparse sampling may miss short manipulations. Face numbers apply only within a frame and do not identify people across time.

## 6. Experimental sensitivity diagnostics

When opted in, exactly one representative face is tested: the highest-scoring analyzed face in an image, or in the peak video sample. The same detected crop is transformed using JPEG quality 75 and 50% bilinear downscale/restore. Classification and 4 x 4 occlusion attribution are recomputed for each variant.

The record includes raw score shifts, score range, largest absolute shift and cosine alignment of positive attribution vectors. Alignment is unavailable if either positive map is negligible. No categorical stability cutoff is asserted, and the diagnostics do not modify the original score or verdict. Stable predictions can be wrong.

## 7. Verification and observed failures

Functional regression tests cover content validation, decoding, unsupported inputs, inference failure, attribution behavior, quality flags, video timing/aggregation, local persistence, deletion, reports and optional diagnostics. The final release has 39 passing backend tests. The one observed warning is an upstream Starlette/AnyIO deprecation warning. A successful build/readiness/smoke check verifies software integration, not detector accuracy.

Prior live observations on the prepared laptop are recorded in the day-by-day verification notes:

| Public demo condition | Observation | Interpretation |
|---|---|---|
| Original astronaut portrait | About 3.5/100 raw fake score | One model response, not proof of authenticity |
| Same fixed crop, JPEG quality 75 | About 2.4/100 | Measured transformation response |
| Same fixed crop, 50% downscale/restore | About 72.0/100; 68.47-point shift | Strong sensitivity / false-alarm risk |
| Encoded six-second genuine-source montage | About 85.3 mean and 98.9 peak; 11 of 16 samples scored | Baseline failure under this encoding/framing pipeline |
| Montage's no-face section | Five sampled frames unscored | Correct unsupported-input handling |

These are public-fixture integration examples, not a representative benchmark. No AUROC, journal accuracy, fairness, calibration or robustness improvement is claimed. Fresh release smoke results are in `release-smoke.json` and the final checks are summarized in `DAY5_VERIFICATION.md`.

## 8. Reproducibility and data handling

The source package includes exact direct/frozen Python dependency records, a JavaScript lockfile, the immutable model revision, reference model SHA-256 fingerprints, setup/start scripts and a file-hashed submission manifest. Model weights and installed environments are deliberately excluded from the ZIP and obtained during setup. The prepared laptop uses an isolated environment based on the Codex bundled Python runtime; another computer needs its own Python 3.12 installation or an explicit compatible interpreter path.

Each analysis stores an original-upload SHA-256 identifier, timestamps, app/model versions, options, results and derived evidence. A hash is not a digital signature or authenticity guarantee. Saved data stays local until deletion. Reports may contain filenames and facial imagery and must be handled accordingly. The server is a single-user loopback prototype, not a public deployment with accounts or authorization controls.

## 9. Research plan beyond the prototype

Candidate question: **Does quality-conditioned prediction and attribution stability improve recognition of detector errors under unseen manipulation and media degradation?**

Before a journal submission:

1. Complete a focused prior-art comparison covering generalized detection, calibration/selective prediction, attribution stability and degradation-aware learning. Existing methods mean the current module combination cannot itself establish novelty.
2. Obtain licensed genuine/deepfake development and test data. Group original sources, their manipulations, frames and identities to prevent leakage. Include independent datasets and newer held-out generators.
3. First validate or replace the baseline, including framing/preprocessing sensitivity and genuine-video false positives. Do not tune a detector to the public demo alone.
4. Compare raw-score baselines, quality-only error prediction, score sensitivity and additional attribution alignment. Compare error rates at matched coverage rather than improving metrics by rejecting more inputs.
5. Evaluate cross-dataset AUROC, false positives/negatives, risk-coverage, calibration, localization where masks exist, latency and memory. Bootstrap confidence intervals by source/video rather than correlated frames.
6. Publish the protocol, splits where permitted, ablations, failure analysis and limitations. Treat any novelty or performance improvement as a hypothesis until the experiments support it.

## References and implementation sources

- Model card and weights: https://huggingface.co/dima806/deepfake_vs_real_image_detection
- DeepfakeBench reproducible detection framework: https://github.com/SCLBD/DeepfakeBench
- FaceForensics++ source/dataset information: https://github.com/ondyari/FaceForensics
- Celeb-DF source/dataset information: https://github.com/yuezunli/celeb-deepfakeforensics
- Occlusion attribution definition: https://captum.ai/api/occlusion.html
- Vision Transformer processor/model documentation: https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/vit
- OpenCV video capture API: https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html
- Public astronaut image provenance: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut
