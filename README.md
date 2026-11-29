# VeriTrace - application and research pipeline

**Deployment release v0.7.1 (29 November 2026):** Use the isolated production runtime and protected single-server configuration in [DEPLOYMENT.md](docs/DEPLOYMENT.md). See [PRODUCTION_REVIEW.md](docs/PRODUCTION_REVIEW.md) for verification and remaining limitations. The original setup below is retained for local research reproduction, not Internet hosting.

## GitHub source checkout

This repository contains application/research source, tests, configurations and documentation. Datasets, trained weights, user uploads/history, generated experiment artifacts, dependency folders and built frontend files stay on the local machine. Historical document links into `output/`, `data/` or `models/` refer to those local artifacts and are not included in a GitHub clone.

On Windows, install Python 3.12 with pip and Node.js 22, then run from the cloned project folder:

```powershell
.\scripts\setup.ps1
.\scripts\start.ps1
```

For a source checkout, run setup without `-SkipFrontend` so the UI is built. Model downloads require internet during setup. Research datasets, fitted research checkpoints and demo media require separate preparation; the application setup does not recreate the completed journal experiments. See [QUICKSTART.md](QUICKSTART.md) for the packaged-demo workflow and [journal scope](docs/JOURNAL_SCOPE_REVIEW.md) for the research boundaries.

## Governing journal scope (3 November 2026)

New project work follows [JOURNAL_SCOPE_REVIEW.md](docs/JOURNAL_SCOPE_REVIEW.md): a controlled empirical study of **still-image facial deepfake detection under dataset shift, JPEG compression, resizing and blur**. See [the implementation alignment and remaining work](docs/JOURNAL_ALIGNMENT.md). Root [AGENTS.md](AGENTS.md) records this direction for future development. Earlier broad accuracy-improvement, fusion and product roadmaps are historical where they conflict with this scope. Existing application features remain available as engineering context; their presence is not evidence for the journal's accuracy or novelty claims.

## Research/application baseline: v0.7.0 (2 November 2026)

**Journal targeting — 4 November 2026:** The [verified comparison](docs/JOURNAL_TARGET_REVIEW.md) includes subscription and paid open-access routes. SN Computer Science is the provisional first option; PLOS One is an alternative. A [structured abstract, cover-letter draft and disclosure starting point](docs/JOURNAL_TARGET_ADAPTATION.md) are ready for author review. No journal is selected and nothing has been submitted.

**Manuscript draft — 4 November 2026:** The [journal-neutral draft](docs/JOURNAL_MANUSCRIPT_DRAFT.md) now includes methods, verified results, discussion, references and linked figures. Baseline/primary tables and all six thresholds are populated from saved metrics with a [revision-2 numeric evidence ledger](output/research/journal-manuscript-revision-20261104/evidence-ledger.json). The closest-paper citation metadata is corrected; the prior draft is preserved and all scientific text/tables remain unchanged. [Submission readiness](docs/JOURNAL_SUBMISSION_READINESS.md) identifies remaining author, literature, target-selection and release work; the draft is not yet submission-ready.

**Journal evaluation completed — 4 November 2026:** [Verified findings](docs/JOURNAL_RESULTS_REVIEW.md) and [results with figures](output/research/journal-results-20261104/results.md) are available. Source baseline AUROC is 0.9409 (ResNet18) and 0.9723 (ViT-B16), but external AUROC is 0.4277 and 0.4491; both have zero external baseline fake recall at their frozen source thresholds. All 125,712 records are accounted for, with 144 metric tables and 12 primary paired intervals independently reproduced. These are bounded empirical findings, not a detector upgrade. Website models remain unchanged.

Journal preparation: [closest-study comparison](docs/JOURNAL_RELATED_WORK.md), [v1 development protocol](docs/JOURNAL_PROTOCOL.md) and the [final evaluation specification of 4 November](docs/JOURNAL_FINAL_EVALUATION.md) are available. Controlled CPU timing, cross-dataset screening and development regression checks are complete. The final run uses `output/research/journal-final-v1-20261104`; read its `status.json` for actual execution/completion state. Protocol preparation is not an accuracy result.

The completed [source-fitting stage](docs/JOURNAL_SOURCE_STAGE.md) covers the audited source split, frozen ResNet18/ViT features and matched classification heads. The [12-condition development check](docs/JOURNAL_DEVELOPMENT_MATRIX.md) also completed with verified raw predictions and paired multi-seed analysis. These development stages do not score final-test or external data.

[Precision planning and holdout preparation](docs/JOURNAL_PRECISION_AND_HOLDOUT.md) preserve the source sample, audited public FaceForensics++ metadata and the original access-request plan. The direct-download amendment below replaces the access-dependent candidate.

The user's later request to avoid an approval wait is handled by the [direct-download DeepfakeTIMIT/VidTIMIT alternative](docs/JOURNAL_OPEN_DATA_ALTERNATIVE.md). Acquisition is complete: 640 verified frames yield 600 fixed crops plus 40 explicit alignment-failure records across 16 subject-pair groups. The final runner enforces a complete freeze before classifier inference and preserves all failures. Earlier disabled JSON configurations remain historical records.

The website now has one automatic analysis flow with **Image / Video** inputs. Results show **REAL / FAKE / INCONCLUSIVE**, a tentative media-type assessment, model support as a percentage, and a short reason. Expand detailed analysis for observations, measured human face landmarks, conservative cat face regions, actual Grad-CAM, and automatic processing-consistency checks. The redesigned interface includes illustrated How it works, saved history and matching PDF/JSON reports. Research, model-limitations and audit controls have been removed from the interface.

Open **http://127.0.0.1:8000** or double-click **Start VeriTrace.cmd**. Fresh setup uses `scripts/setup.ps1`, which installs both classifiers and the pinned YuNet landmark model. See [v0.7 implementation and verification](docs/RELEASE_V07.md).

The classifiers and new screening thresholds are **not independently validated**. Percentages are uncalibrated model support, not measured accuracy. For INCONCLUSIVE, the percentage describes the underlying binary signal; it is not confidence in the inconclusive category. Animal support is limited to cat regions, with no invented animal landmarks. This release changes the workflow and evidence, not the models' established generalization limitations.

## Previous v0.6 release and research history (superseded UI)

Start with [the reassessed solution and research scope](docs/SOLUTION_V06.md). The website now supports **whole-image AI generation detection** (a separate, locally installed SigLIP model) and **facial deepfake detection** (existing ViT). Image results show an actual uncalibrated 0-100 score, four processing probes, visual attribution, history and PDF/JSON exports. Whole-image mode optionally audits attribution for the probe with the largest score change. The Research & evaluation page displays measured prior experiments, including external failures.

Double-click **Start VeriTrace.cmd** and open **http://127.0.0.1:8000**. For fresh setup, run `scripts/download_general_model.py` as well as the existing facial-model downloader. The additional checkpoint is about 372 MB. It is already installed in this prepared workspace.

No calibrated confidence or broad accuracy claim is enabled. The latest multi-method research checkpoint completed with **45% balanced accuracy and 4% fake recall on 100 HiDF images** and is not deployed. Details are in `output/research/multimethod-20261102/report.md`. The targeted evidence policy is a testable research hypothesis, not proven novelty. Older experiment descriptions below are historical and can contain superseded pending-status statements.

New API options: `POST /api/analyses` accepts `analysis_mode=general|facial` (legacy default: facial). In general mode, `stability_check=true` adds the one-map targeted audit. `/api/health` reports each model separately. `/api/research-summary` returns aggregate metrics only. `scripts/evaluate_general.py` evaluates a source-disjoint labeled manifest with four fixed probes; it never activates confidence or verdict thresholds.

The longer-term research plan now has training, localization, four-probe feature extraction, group-disjoint reliability fitting, calibration and selective-risk ablations. Start with [the research protocol and commands](docs/RESEARCH_PLAN.md) and [initial literature audit](docs/LITERATURE_AUDIT.md). The [first CNN experiment](docs/BASELINE_RESULTS.md) is complete: held-out AUROC 0.6146 and raw-threshold accuracy 58.10%. Its acceptance policy abstains on all test samples; it is unsuitable for deployment. The app still uses the earlier unvalidated baseline. Historical Day 1–5 reports describe earlier builds.

For the directly accessible OpenForensics subset and the 15 GB dataset storage policy, see [dataset acquisition and preparation](docs/OPENFORENSICS_DATA.md). Downloaded data stays under `data/research/openforensics/` and is excluded from source/submission packages.

The frozen-ViT adapter experiment is complete: 99.40% raw accuracy on 2,000 OpenForensics test crops. See [results and provenance limitations](docs/ADAPTER_EXPERIMENT.md). The [frozen-policy external evaluation](docs/EXTERNAL_EVALUATION.md) achieved only 50.00% on 1,000 Swappir images, missing every fake. [Failure diagnostics](docs/EXTERNAL_FAILURE_ANALYSIS.md) reproduced these predictions and verified official preprocessing; the model and acceptance policy do not generalize to this subset.

Local facial deepfake research platform. React interface + FastAPI + pretrained ViT CPU inference. Images are never sent to an inference service. This is an unvalidated baseline, not an authenticity certificate.

The [ImageNet-pretrained ResNet18 control](docs/RESNET_CONTROL.md) also completed: 99.05% raw accuracy on OpenForensics, but 50.00% on the same Swappir subset. Both models miss all external fakes. The backbone comparison does not resolve the need for broader training domains and a new untouched external holdout.

A [general-purpose ImageNet-pretrained ResNet18 control](docs/RESNET_CONTROL.md) is now running with automatic evaluation and reporting. Its results are pending; no new accuracy claim is available yet.

Start with [QUICKSTART.md](QUICKSTART.md). The prepared laptop can launch with **Start VeriTrace.cmd**. For presentation and handoff, see the [demo guide](docs/DEMO_GUIDE.md), [technical project report](docs/PROJECT_REPORT.md), and [final verification](docs/DAY5_VERIFICATION.md).

The submission archive is generated under `output/submission/` with a per-file SHA-256 manifest and an archive checksum. It contains source, a built UI, documentation and public demo fixtures. It excludes model weights, installed dependencies, private history and uploaded media. Setup on a new machine needs the pinned model/dependency downloads; runtime inference stays local.

## Included

- JPEG/PNG/WebP content validation, 10 MB / 20 MP limits, orientation correction.
- Single CPU worker, job progress, frontal face detection, up to four per-face model scores.
- Face-box previews, input quality measurements, explicit no-face/missing-model/inference errors.
- Per-face 4 × 4 occlusion attribution, original/overlay controls, and evidence-based explanations.
- Short MP4 uploads: 30 seconds, 50 MB, Full HD, up to 120 FPS / 3600 frames.
- Up to 16 evenly spaced video samples, per-frame scores, explicit unscored gaps, clickable timeline, and playback seeking.
- Mean and peak sampled-frame scores, sample coverage, and attribution on the highest-scoring sampled frame.
- Face-resolution, standardized edge-detail, and exposure warnings (heuristics, not confidence).
- Offline labeled-image evaluation with source-split and duplicate-content checks.
- Persistent SQLite history with reopen, pagination, and explicit permanent deletion.
- PDF and JSON report downloads with model revision, original-input SHA-256, evidence, coverage, and limitations.
- Optional JPEG/resizing/blur sensitivity check on one representative face, including attribution alignment.
- Responsive analysis interface; closing an analysis preserves its saved history.
- Tests for decoding, input validation, errors, and unsupported-input behavior.

Calibrated confidence and validated verdict thresholds are not implemented. Verdicts remain inconclusive until validation. No simulated scores are used. Attribution adds 17 inference views per face; CPU latency is higher than score-only analysis. Optional stability adds another 68 views on one face. If optional evidence fails, the base analysis remains available.

## Run this prepared workspace (PowerShell)

```powershell
.\scripts\start.ps1
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs. Keep the terminal open; Ctrl+C stops the server. Use only one server worker because jobs are in process memory.

## Fresh setup (Python 3.12 and Node.js 22)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe scripts/download_model.py
cd frontend
npm ci
npm run build
cd ..
.\scripts\start.ps1
```

The model download is approximately 343 MB; PyTorch and dependencies require additional disk space. Internet is needed for setup. Model files are stored under `models/baseline-vit` and ignored by Git. An optional Google Fonts stylesheet is requested by the interface; system fonts are used when offline. Uploaded images stay local.

This laptop did not have a system Python installed. Its `.venv` was created using the Codex bundled Python 3.12 runtime. Keep that runtime installed or recreate `.venv` using your own Python 3.12. Dependencies were installed into `.venv`, not globally.

## Development

```powershell
# Terminal 1, project root
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Terminal 2
cd frontend
npm run dev
```

Vite proxies `/api` to the local backend. After changing the interface, rebuild it to update the single-server version on port 8000.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
cd frontend
npm run build
```

## API

- `GET /api/health`: API status and checkpoint availability.
- `POST /api/analyses`: multipart `file`; returns job ID (202).
- `POST /api/videos`: multipart MP4 `file`; validates format and limits, returns job ID (202).
- `GET /api/analyses/{id}`: queued/processing/completed/failed, model metadata and results.
- `GET /api/analyses/{id}/preview`: sanitized JPEG preview.
- `GET /api/analyses/{id}/evidence/{face_index}/{view}`: zero-based face index, `original` or `overlay`, returned as JPEG. Binary assets are excluded from the job JSON.
- `GET /api/analyses/{id}/frames/{frame_index}`: analyzed video sample JPEG, zero-based source-frame index. Samples are available after completion.
- `GET /api/history?limit=10&offset=0`: completed/failed saved records; max page size 50.
- `GET /api/analyses/{id}/report.pdf`: downloadable PDF report.
- `GET /api/analyses/{id}/report.json`: JSON record without binary evidence/internal memory metadata.
- `DELETE /api/analyses/{id}`: remove the record, cached result, and all saved evidence. Running jobs cannot be deleted.

Completed/failed analyses are saved automatically to `data/history.sqlite3`, including result JSON, resized previews, sampled video JPEGs and evidence crops/overlays. This is a local, unencrypted SQLite database protected by your Windows account/filesystem permissions; it is ignored by Git. Records remain until explicitly deleted in **Analysis history**. Deletion removes database rows and evidence using SQLite secure_delete, but does not erase downloaded reports, external backups, or guarantee forensic erasure on SSDs. Binary evidence has a 250 MB logical cap; when full, saving fails visibly while the current result remains available for download. Delete old records to free logical capacity; SQLite may reuse allocated disk space without shrinking the database file.

The in-memory cache is temporary and is evicted after one hour or to admit new jobs; this does not delete saved history. Closing an analysis clears only the current view. Original image uploads are not written to history, though resized/cropped visual derivatives are saved. Original video uploads are temporarily stored under `data/uploads/veritrace-<uuid>.mp4` and deleted after processing or failure; matching interrupted-job files are removed at the next server startup. Multipart parsing may spool files temporarily. Run only one server worker. The browser retains a local object URL for original-video playback while the file is selected; archived video records retain sampled frames, not the original player source.

The API remains loopback-only without authentication; do not expose it to the internet. Downloaded reports contain filenames, input hashes, and visual evidence; share them deliberately.

## Day 4: reports, history, and optional stability

Run an analysis, then use **Download PDF report** or **Download JSON**. The report includes the original-input SHA-256 fingerprint, timestamps in UTC, model revision, score semantics, visual evidence, quality heuristics, video sampling coverage, optional sensitivity results, and limitations. A fingerprint identifies the uploaded bytes; it is not a digital signature or proof of authenticity. Non-ASCII filename characters are represented as explicit escapes in PDF text to avoid unsupported glyphs in the portable font.

Use **Analysis history → Open analysis** to reopen saved results after a browser/server restart. **Delete** opens an inline permanent-deletion confirmation. Original videos cannot be replayed from archived records, but timeline images and evidence remain available.

Enable **Include compression, resizing & blur sensitivity check** before uploading/starting an analysis. For the highest-scoring analyzed face (in the peak video sample for videos), the system compares:

- Original crop and attribution.
- JPEG quality 75 and 50 versions, each reclassified with recomputed 4 × 4 attribution.
- 50% bilinear downscale followed by restoration, reclassified with recomputed attribution.
- Mild Gaussian blur (radius 0.7), reclassified with recomputed attribution.

It records raw score shifts, score range, largest absolute shift, and cosine alignment of positive attribution. The face box remains fixed. Map alignment is unavailable when either map has negligible positive support. These are experimental diagnostics, not calibrated confidence or detection guarantees; stable predictions can be wrong. The optional check does not change the base score or verdict.

## Video analysis and demo

Choose **Video**, upload a short MP4, and select **Analyze video**. The timeline lists every sampled timestamp, including samples without a usable face. Click a sample to inspect its frame and seek local playback. H.264 MP4 is recommended for browser playback; another MP4 codec may decode for analysis but fail in the browser.

- Video score = mean of the maximum face score in each sample containing a usable face. No-face samples are excluded, never assigned zero.
- Peak sample score is displayed separately. Highest-scoring timestamps are review priorities, not confirmed manipulations.
- Up to four largest frontal faces per sampled frame. Counts are detections, not unique people. Conservative adjacent-sample box tracks are available; they do not establish biometric identity.
- Attribution/quality evidence below the timeline is for the peak sampled frame only. Each other sample has individual face scores and quality information in the timeline.
- Sparse sampling can miss brief edits; audio is not analyzed. Duration is estimated from frame count / nominal FPS. Decoder timestamps are used where valid; fallback estimates are labeled.
- Container/header, timing, resolution, and actual frame decoding are checked; truncated or inconsistent streams fail rather than silently reporting complete coverage.
- OpenCV's bundled FFmpeg backend handles decoding. A separate FFmpeg installation is not required for normal application use.

A six-second H.264 integration demo is available at `data/samples/video-demo.mp4`: a public NASA portrait with a small pan, followed by a no-face section. It is **not** labeled deepfake evaluation data. To regenerate it, install the optional `imageio-ffmpeg==0.6.0` helper and run:

```powershell
.\.venv\Scripts\python.exe scripts/make_demo_video.py
```

Known baseline failure: this genuine-source encoded demo produced high fake scores, despite the original still portrait scoring low. Treat it as an encoding-sensitivity / false-alarm example. A working upload and timeline do not establish detector accuracy. Details are in `docs/DAY3_VERIFICATION.md`.

## Evaluate labeled samples

Create a CSV using `docs/evaluation-manifest.example.csv` as a format reference; its example image paths are placeholders. Obtain media with suitable research permissions first. Include independent sources in development and test sets, and group all frames/derivatives from a source under the same `source_id`. Use identity-disjoint groups too where feasible. Do not assign fake labels to ordinary edited photographs as substitutes for labeled deepfakes.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py data/my-manifest.csv --output data/evaluation.json
```

Paths resolve relative to the CSV. The tool reports AUROC, coverage, false positives/negatives, and F1 at a fixed diagnostic threshold of 0.5, separately by split. Unsupported/failed images are counted outside scored coverage. Both classes are needed for AUROC. The tool does **not** select or activate verdict thresholds, calibrate confidence, or establish generalization from a small sample. Evaluation JSON contains sample paths, labels and source IDs; keep it private with your dataset.

A prepared OpenForensics subset is now available at `data/research/openforensics/prepared/manifest.csv`: 9,951 labeled facial crops with aligned face-region masks, occupying approximately 4.57 GB including source data. The full data audit passed on 31 October 2026. See [dataset details and training commands](docs/OPENFORENSICS_DATA.md). Initial CNN training, calibration and held-out evaluation are complete; see [measured results and limitations](docs/BASELINE_RESULTS.md). Pretrained comparisons and external validation remain outstanding. The evaluation CLI currently accepts still images, not videos; video-level research evaluation remains future work.

See [model documentation](docs/MODEL_CARD.md) for exact preprocessing, model provenance, known limitations, and required evaluation before research claims.
