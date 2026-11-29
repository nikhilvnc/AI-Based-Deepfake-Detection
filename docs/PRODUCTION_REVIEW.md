# Production review — 29 November 2026

Release v0.7.1 prepares the existing application for protected single-server deployment. No detector checkpoint, threshold, scientific protocol, historical report, or decision architecture was replaced. The unsuccessful three-class candidate remains inactive. Deployment hardening is engineering work, not new journal evidence.

## Changes

- Added fail-closed production settings, workspace authentication, Host/Origin checks, security headers, restricted API documentation, upload admission limits and model SHA-256 verification.
- Persist queued jobs before dispatch, clean up failed submissions, and turn interrupted jobs into explicit failures after restart.
- Avoid loading all saved media blobs during status polling; retrieve individual assets directly. Bound history by record count as well as asset bytes.
- Created a separately pinned production environment with patched dependencies, leaving the historical research environment intact.
- Self-hosted the existing fonts with license files; corrected hosted privacy/history wording. Removed unused React components, icon imports and obsolete styles without redesigning the active interface.
- Added a non-root container, resource constraints, persistent storage, HTTPS proxy example, environment template, deployment setup script and operational instructions.
- Added security/recovery/storage regression tests and a reproducible real-model image/video HTTP smoke test. Fixed a pre-existing persistence test that accidentally depended on real-model cold-start time.

## Verification artifacts

Local artifacts under `output/production-review` are excluded from source control and contain generated test reports/media:

- `e2e-results.json`: passed real-model image/video submission, landmarks, Grad-CAM, consistency probes, previews, JSON/PDF exports, history, deletion and temporary-video cleanup. Also verifies authentication, origin rejection and invalid-upload handling. The smoke test uses its own temporary data directory.
- `dependency-audit-before.json` and `dependency-audit-after.json`: comparison against published PyPI release advisories. The production audit checked 54 installed packages with zero active advisories and zero lookup errors. This is not an OS/container security scan or a guarantee that no vulnerability exists.
- `npm-audit.json`: zero reported frontend dependency vulnerabilities.
- `tests-full.txt`: 186 tests passed in the preserved research environment (one legacy Starlette deprecation warning). Production-runtime application subset: 64 tests passed. The full research suite uses packages intentionally absent from the production runtime.
- Browser verification: ready state, history navigation, saved analysis, expandable observations, facial landmarks and Grad-CAM rendered successfully; no captured console errors.
- Production `pip check`, model integrity verification and the Vite production build passed.

Reproduce the isolated HTTP smoke test using `.venv-production/Scripts/python.exe scripts/smoke_deployment.py` on Windows. It starts and stops its own server; inspect its arguments with `--help` if adapting paths/platforms. Test tooling is separate from container runtime dependencies.

## Remaining boundaries

The container build and actual public HTTPS deployment have not been executed because Docker is unavailable on this machine. Linux dependency compatibility, volume permissions, TLS and host capacity must be verified on the deployment target. No external load test, penetration test or OS-image scan has been completed.

Authentication is for one shared workspace, not separate user ownership. There is no durable distributed queue, multi-replica support, per-user quota or individual account revocation. Protect the deployment accordingly.

Detector scores remain model outputs, not calibrated probabilities of truth. Generalization weaknesses documented in the journal study remain; this work does not establish improved accuracy. Grad-CAM shows model influence, not a proven manipulation mask. Video inference samples frames and does not analyze audio. Existing saved reports retain their original runtime/model provenance; dependency updates are not a re-evaluation of frozen research results.
