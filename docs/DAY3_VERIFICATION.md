# Day 3 implementation

## Delivered

- MP4 upload and validation: 50 MB, nominal 30 seconds, Full HD, 120 FPS / 3600 frame caps.
- Bounded sequential decoding with 16 uniform samples, timestamps, per-frame face scores and quality metadata.
- Mean/peak score summaries, explicit sample coverage and no-face gaps, ranked review timestamps.
- Clickable timeline, local original-video playback seeking, selected frame with face boxes and quality findings.
- Occlusion attribution for the highest-scoring sampled frame. No-face and failed-decode outcomes are explicit.
- Temporary input deletion on completion, rejection and failure; matching interrupted-job cleanup on startup.

## Automated verification

- 26 backend tests pass; one upstream Starlette/AnyIO deprecation warning.
- Tests cover real MP4 decoding and timing, short-clip sampling, invalid format, duration limit, upload size, missing models, no-face results, aggregation with gaps, endpoint deletion, decode failure and cleanup.
- React production build succeeds; dependency lock updated to app v0.3.0.

## Limits

This is integration work, not a detector accuracy evaluation. No labeled genuine/deepfake video benchmark was available. Scores are uncalibrated and verdicts remain Inconclusive. Sparse sampling can miss short manipulations. The model is frame-based; identity tracking, audio, and learned temporal analysis are not implemented.

The generated demo uses the public NASA astronaut image already documented in `DAY1_VERIFICATION.md`, followed by blank frames. It is not a deepfake test set.

## Live browser verification and observed model error

- Generated six-second H.264 MP4: 144 total frames; 16 sampled; 11 samples with faces, 5 without. Frame coverage: 11.1%.
- Full CPU analysis including peak-frame attribution completed in 25.09 seconds (including initial model loading).
- UI verified: video selection/upload, processing/completion, timeline bars, ranked timestamps, selected-frame preview and face boxes, and no-face sample selection.
- Clicking the sample at 5.125 seconds sought the original player to exactly 5.125 seconds (duration 6 seconds; readyState 4). The sample correctly displayed no score.
- Temporary video upload directory was empty after completion.
- Important baseline failure: this genuine-source encoded demo received a mean raw fake score of approximately 85.3/100 and a peak of 98.9/100, versus ~3.5/100 for the original still portrait in Day 2. This exposes sensitivity to the encoding/framing pipeline. It is a false-alarm example, not a successful authenticity prediction. Do not claim reliable video detection from this integration.
- No thresholds were tuned on this sample. Representative real/deepfake development and held-out video datasets are required before deployment claims or verdict activation. Robustness to compression is a priority for subsequent model evaluation.
