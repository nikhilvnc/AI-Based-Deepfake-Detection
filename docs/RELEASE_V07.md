# VeriTrace v0.7 — automatic media analysis

## Delivered experience

- Only Image and Video upload modes; no user choice between AI generation and facial manipulation.
- Four summary fields: REAL / FAKE / INCONCLUSIVE, tentative media type, model support percentage, and short reason.
- Expandable observations, human facial features, conservative cat face regions, actual whole-image and per-face Grad-CAM, and processing consistency.
- Video sampling timeline and representative-frame evidence; up to 16 frames, with whole-scene scoring even when no face is found.
- Responsive green/neutral interface, illustrated four-step How it works, persistent history and PDF/JSON downloads.
- Removed research/evaluation, models/limitations, optional targeted audit, and development-workspace labels from the product UI. Historical research files remain available in the repository.

## Implemented decision rule

The pinned SigLIP whole-image classifier checks AI generation. The pinned ViT classifier checks up to four detected human faces. Four transformations (JPEG 75, JPEG 50, half-size restoration and light blur) check score stability. Video checks every sampled frame and applies transformations to the representative frame only.

The `screening-consensus-015-085-v1` policy yields FAKE when at least one applicable channel stays at or above 0.85 across checked conditions, REAL when all applicable channels stay at or below 0.15, otherwise INCONCLUSIVE. Missing consistency evidence, very poor exposure, or more than four human faces can force abstention. These are heuristic, unvalidated thresholds. A high signal on one channel can dominate another channel; this rule is not a trained multiclass classifier.

Percentages are the stronger binary support derived from channel averages, explicitly uncalibrated. For INCONCLUSIVE the interface also names the underlying REAL/FAKE direction and says the verdict is withheld. They must not be described as measured accuracy, calibrated probabilities, or confidence in the INCONCLUSIVE category. Creation-method labels are tentative: the two classifiers do not definitively separate all synthetic or edited media. Uncertain types are Undetermined.

Grad-CAM uses actual activation gradients (SigLIP AI class and ViT fake class), with source selection and original/overlay controls. Color indicates model influence, not verified edited-pixel localization. No heatmap is fabricated when evidence is unavailable. Broad robustness or journal novelty has not been demonstrated by these implementation changes.

## Face features and setup

Human landmarks come from OpenCV YuNet at a 0.90 detection threshold plus geometric checks, not proportional points drawn inside arbitrary boxes. Five measured landmarks identify eyes, nose and mouth corners. Cat regions require agreement between two bundled OpenCV cat cascades; cat landmarks and other animal species are not supported. Plausibility filters reduce false detections but cannot guarantee none, and detection cannot establish that a depicted human or animal is genuine.

`scripts/download_face_features.py` downloads the official YuNet model from OpenCV Zoo revision `48b10fa505aeb51fbd127fc60a5c660040e823b7`, checks SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, and preserves the model's MIT license in `models/face-features/LICENSE`. Fresh setup now downloads both classifiers and YuNet. Inference runs locally.

The UI sends `analysis_mode=auto` to `/api/analyses` or `/api/videos`. The legacy facial default and existing explicit modes are retained for API compatibility and historical tests. Health exposes `unified_ready`; the interface requires both classifiers and the landmark model.

## Verification on this workspace

- 104 backend tests passed; one existing Starlette/AnyIO deprecation warning.
- Production frontend built successfully.
- Real browser upload of the public astronaut image: one human face, five measured landmarks, whole-image and face Grad-CAM; INCONCLUSIVE, approximately 50.8% underlying REAL support, 18.49 seconds in the HTTP run.
- Real automatic MP4 run: 16 of 16 samples scored, 11 with usable human faces, 15.04 seconds. The fixture includes a no-face title card and is only a functional test, not an accuracy benchmark. Its FAKE output is not an authenticity finding about its public source images.
- PDF exports rendered and inspected; saved history restores evidence and summary fields.

The pre-existing external evaluation failures still apply. This release supplies a functioning screening prototype and more transparent evidence, not validated detection performance.
