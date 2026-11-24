# Day 5 release verification - v0.5.0

## Release scope

Local demo/submission build: image and short-video analysis, raw scores, occlusion attribution, quality heuristics, sampled-frame timeline, optional sensitivity diagnostics, PDF/JSON reports and persistent local history. This is a functional prototype, not a validated authenticity verifier or a completed journal contribution.

## Checks completed

| Check | Result |
|---|---|
| Backend regression suite | 39 passed; one upstream Starlette/AnyIO deprecation warning |
| Frontend production build | Successful, v0.5.0 |
| npm online audit | 0 reported vulnerabilities at verification time |
| Python dependency consistency | `pip check`: no broken requirements |
| Offline doctor | Python, required packages, built UI, model labels, processor and checkpoint header pass |
| Setup helper | `setup.ps1 -CheckOnly` passes on this laptop |
| Live image with sensitivity | Pass: inference, attribution, two transformation probes, persistence, PDF/JSON and cleanup |
| Live blank image | Pass: Unsupported input with null score, reports and cleanup |
| Live H.264 video | Pass: 16 samples, no-face gaps, timestamp order, mean/peak aggregation, reports and cleanup |
| Release browser check | v0.5.0 loads, video controls work, original saved record reopens with evidence |

Live run details are recorded in `release-smoke.json`. All three checks used included public/generated fixtures and removed only their newly created test records.

## Observed release timings and model behavior

- Public portrait with sensitivity: 48.8 seconds, raw score approximately 3.5/100.
- Blank no-face image: 0.04 seconds, no score.
- Six-second video montage: 10.93 seconds, raw mean score approximately 85.3/100.

Timing varies with initial model loading and system load. The high video score on genuine-source content remains a known false-alarm example. A passed integration check does not establish a correct authenticity prediction. No calibrated confidence, validated verdict threshold, unseen-generator performance or robustness improvement is claimed.

## Release fixes

- Oversized multipart bodies preserve HTTP 413 instead of becoming a generic parser error.
- Hidden RGB under fully transparent pixels is not fed into classification; transparent images are composited on white.
- Inconsistent decoded/estimated timestamp chronology fails explicitly instead of appearing as an ordered timeline.
- Missing preview assets return 404 rather than a server error.
- Startup/readiness diagnostics, pinned-model fingerprint checks, setup helper and Windows launcher simplify handoff.

## Handoff contents

- `QUICKSTART.md`, `scripts/setup.ps1`, `Start VeriTrace.cmd`, `scripts/doctor.py`.
- `docs/DEMO_GUIDE.md`: demonstration sequence, expected behavior and viva questions.
- `docs/PROJECT_REPORT.md`: technical report, objective mapping, architecture, methods, limitations and future study.
- `scripts/smoke_test.py`: repeatable live checks using public/generated fixtures.
- `scripts/package_submission.py`: explicit allowlist, internal per-file hashes and external ZIP checksum.

The archive contains source, the built UI, documentation and public demo assets. It excludes the private SQLite history, uploaded files, weights and installed dependencies. Every included file is verified against the internal manifest, and the ZIP integrity is checked during packaging.

The original saved public-portrait record remained after the live smoke run; only the three newly created smoke records were deleted. A release history preview is saved as `day5-preview.png`.

## Verification boundaries

The complete fresh-machine installation was not exercised on another physical computer. The setup commands, pinned dependency records, model checksums and current-laptop CheckOnly path were checked. A new machine needs Python 3.12 and network access for initial downloads; Node.js 22 is needed only for a frontend rebuild. No formal WCAG, penetration, fairness or adversarial-robustness certification was performed.

Representative licensed real/deepfake data is still needed for detector validation and threshold calibration. The image evaluation CLI provides a starting point; video-level benchmark evaluation and a confirmed novelty claim remain future research work.
