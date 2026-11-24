# Demonstration and viva guide

## Suggested six-minute presentation

1. **Problem and scope (45 seconds).** Introduce a local platform for inspecting facial images and short videos. State that unknown generators, compression, and small faces are difficult. Explain that raw scores are not calibrated certainty.
2. **Image analysis (60 seconds).** Upload `data/samples/astronaut.png`, leave sensitivity off for the first run. Show face detection, raw score, quality flags and attribution. Explain that orange regions influence this model; they are not verified forgery masks.
3. **Sensitivity (60 seconds).** Reopen the existing public-portrait sensitivity record in history, or enable the optional check for a new run. Explain original/JPEG/downscale scores and why stable results can still be wrong. The known resizing shift is a model weakness, not an improvement claim.
4. **Video workflow (90 seconds).** Upload `data/samples/video-demo.mp4`. Show 16 samples, coverage, scored samples, no-face gaps, review timestamps and playback seeking. Explain mean versus peak scores. The clip is a genuine-source integration montage; its high scores expose false alarms.
5. **Reports and history (45 seconds).** Download PDF/JSON, close the current view, then reopen history. Show retained derived evidence and explain that original videos are deleted. Explain permanent deletion without deleting a record you want to keep.
6. **Evaluation and future work (60 seconds).** Show verification notes and the evaluation-manifest format. Distinguish functional tests from real/fake benchmarks. Describe the next study: source-disjoint unseen-generator tests and whether score/map sensitivity predicts errors beyond quality and raw confidence.

## Questions to be ready for

**Did you train the detector?** No. This release integrates a documented pretrained ViT checkpoint with exact preprocessing. The project contribution is the working analysis platform and transparent experimental diagnostics; new model training remains future work.

**Why is the verdict inconclusive?** Labeled validation data is required to select meaningful thresholds. Arbitrary thresholds would create unjustified claims. The actual fake-class score and evidence remain available.

**Is the project novel?** Novelty of the complete research proposal is not established. Attribution, uncertainty and augmentation have prior work. A candidate study is whether quality-conditioned evidence stability adds error-prediction value under unseen manipulations; it needs a fuller literature review and ablations.

**What does the heatmap prove?** It measures the fake-score change when one of 16 input regions is masked. It can reveal the model's sensitivity; it does not prove a face was manipulated.

**How do you evaluate generalization?** Keep source videos/identities and derivatives separated; select settings only on development data; test on independent datasets/generators and degradations. Report AUROC, false-positive/negative rates, coverage and calibration, plus explanation and latency measures.

**What is missing?** Validated detector accuracy, calibrated confidence, learned temporal features, identity tracking, audio detection, pixel-level manipulation masks, and a verified journal novelty claim.

## Demonstration precautions grounded in current behavior

- Run the readiness check and prepare local samples before presenting.
- Keep the terminal open and internet available for first-time setup. After setup, inference is local.
- Leave sensitivity off for the first live run if time is short; use a saved sensitivity analysis to explain it.
- Do not demonstrate the genuine-source video as a successful fake detection example.
- Replace the sample report with a report from your own authorized test data only when its provenance and labels are known.
