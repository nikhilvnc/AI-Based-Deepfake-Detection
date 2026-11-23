# VeriTrace - submission quick start

**v0.7:** Choose **Image** or **Video**, upload your file, and select **Analyze**. The platform automatically checks the whole scene and detected human faces. The result gives a verdict, tentative media type, model confidence percentage and reason. Expand **Explore detailed analysis** for observations, facial features, Grad-CAM and consistency checks. See [current implementation notes](docs/RELEASE_V07.md). Both classifiers and the face-landmark model are installed on this laptop; `scripts/setup.ps1` installs all three on a new machine.

This is a functioning local research prototype. It produces uncalibrated model scores, attribution, video sampling evidence and experimental sensitivity measurements. It is not a validated authenticity verifier.

## On this prepared laptop

1. If the app is already running, open http://127.0.0.1:8000.
2. Otherwise double-click **Start VeriTrace.cmd** in the project folder, or run `scripts/start.ps1` from PowerShell.
3. Keep the server terminal open. Stop it with Ctrl+C when finished.
4. Use **Analysis history** to reopen completed records. Closing an analysis does not delete its saved history.

If port 8000 is occupied, check whether the existing VeriTrace server is still running before starting another copy. Only one process/worker should run at a time.

## On another Windows computer

Extract the entire submission ZIP first. Do not run from inside the ZIP viewer.

Requirements: Python 3.12 with pip, internet for initial setup, approximately 16 GB RAM recommended, and enough free disk space for PyTorch/model/dependencies. No NVIDIA GPU is required. Node.js 22 is needed to rebuild the UI, but the ZIP also contains a prebuilt UI.

In PowerShell from the extracted `VeriTrace` folder:

```powershell
.\scripts\setup.ps1 -SkipFrontend
.\scripts\start.ps1
```

To rebuild the frontend too, install Node.js 22 and omit `-SkipFrontend`. To choose an explicit Python installation:

```powershell
.\scripts\setup.ps1 -PythonExe 'C:\Path\To\Python312\python.exe' -SkipFrontend
```

Setup installs the recorded dependency versions, downloads the immutable model revision and checks its SHA-256 fingerprints. It does not download an evaluation dataset. Runtime inference is local. Google Fonts are optional; the interface falls back to system fonts without internet. The `Start VeriTrace.cmd` launcher avoids PowerShell script-policy issues after setup; no security-policy change is required by the application.

## Pre-demo checks

```powershell
.\.venv\Scripts\python.exe scripts/doctor.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

For live integration checks with the server running:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_test.py
```

This uses only the included public portrait, a blank generated image and the demo video. It deletes only analysis records created by that run. `--keep` retains those demo records. A successful smoke test establishes integration, not accuracy.

## Demo assets

- `data/samples/astronaut.png`: public-domain NASA portrait via scikit-image. Source documented in `docs/DAY1_VERIFICATION.md`.
- `data/samples/video-demo.mp4`: six-second H.264 montage derived from that portrait, followed by a no-face section. It is not a labeled deepfake example.
- `output/pdf/day4-sample-report.pdf`: example report for that public portrait, including observed resizing sensitivity.
- `docs/DEMO_GUIDE.md`: suggested demonstration sequence and expected behavior.

## Troubleshooting

| Symptom | Action |
|---|---|
| Model setup required | Run setup, or `scripts/download_model.py`, then doctor |
| Download/network failure | Reconnect and rerun setup; do not replace the model with unverified weights |
| Server terminal closes | Run the launcher from a terminal to read the error; check Python/runtime paths |
| Browser cannot play MP4 | Export H.264 MP4; the decoder may still provide sampled-frame analysis |
| No usable face | Use a larger front-facing portrait; this baseline can miss profiles/occlusions |
| High fake score on genuine media | Known model limitation; show raw scores and sensitivity, not an authenticity claim |
| All scored verdicts are Inconclusive | Intentional until thresholds are validated on labeled development data |
| Analysis takes time | CPU work is serialized; videos and optional sensitivity probes add inference views |
| Unsaved history warning | Check free space and history cap; download the live result before closing it |

The ZIP deliberately excludes the local SQLite history, uploads, model weights and `.venv`. These must not be mistaken for missing source files.
