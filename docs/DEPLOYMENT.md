# Deployment guide — v0.7.1

Prepared 29 November 2026. Target: a protected, shared workspace on a single CPU server with persistent storage. All authenticated users share history and deletion permissions. This release does not provide tenant isolation or separate accounts. Keep one process and one replica because the work queue is in memory.

## Prepare the runtime and models

Use Python 3.12 and Node.js 22. Allow approximately 700 MB for model weights, additional space for dependencies, and at least 8 GB host RAM for the proposed 6 GB container limit. These are starting allocations, not capacity guarantees. Model downloads require network access during setup; inference uses local weights.

On Windows, from the repository root:

```powershell
.\scripts\setup-production.ps1 -PythonExe 'C:\path\to\Python312\python.exe'
```

The script creates `.venv-production`, installs CPU PyTorch and pinned production dependencies, downloads the existing models, builds the frontend, and verifies model checksums. It leaves `.venv` and the historical research requirements unchanged. Do not use that legacy research environment for Internet hosting.

On Linux, prepare model files before building the container:

```sh
python3.12 -m venv .venv-production
.venv-production/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv-production/bin/python -m pip install -r requirements-production.txt -c requirements-production-lock.txt
.venv-production/bin/python -m pip check
.venv-production/bin/python scripts/download_model.py
.venv-production/bin/python scripts/download_general_model.py
.venv-production/bin/python scripts/download_face_features.py
.venv-production/bin/python -c 'from backend.model_integrity import verify_models; verify_models()'
```

Models must be present in `models/baseline-vit`, `models/general-siglip`, and `models/face-features`. Production startup verifies their hashes and refuses to start if files differ or the frontend build is missing. Preserve model license/usage conditions when distributing the application.

## Configure protected hosting

Copy `.env.example` to `.env`. Set:

- `VERITRACE_ENV=production`
- `VERITRACE_PUBLIC_ORIGIN=https://your-domain.example` — exact public origin, with no path
- `VERITRACE_USERNAME` — your workspace username
- `VERITRACE_PASSWORD` — a random password of at least 24 characters

Generate a password locally using `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep `.env` private and excluded from Git; use restricted filesystem permissions (for example `chmod 600 .env` on Linux). HTTP Basic authentication protects UI, history, assets and exports. Browser credential caching is not a per-user session system; use a private browser profile on shared devices.

Install Docker with Compose on the target server. From the repository root:

```sh
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=100 app
```

Configure DNS and a host-installed HTTPS reverse proxy. Replace the example domain in `deploy/Caddyfile`, then use it with Caddy. The app port is bound to host loopback; only the HTTPS proxy should be Internet-accessible. Keep the incoming Host and Origin consistent with `VERITRACE_PUBLIC_ORIGIN`. Do not expose an unauthenticated local-mode server to the network. Add perimeter rate limiting/firewall rules appropriate to your host; this release limits upload concurrency but is not a DDoS protection service.

The container runs as a non-root user, with a read-only root filesystem, read-only model mounts, dropped capabilities, a temporary filesystem, and a persistent `analysis-data` volume. `/livez` exposes only liveness without credentials; detailed health is authenticated. Production disables API documentation routes. Model downloads and telemetry are disabled in the container.

## Verify before accepting traffic

Confirm container health, TLS certificate validity, unauthenticated access returning 401, successful sign-in, and a small image/video analysis with preview, detailed evidence, export and history. Test from the actual public origin so Host/Origin protections are exercised. Confirm persistence after a restart. Run your host/container vulnerability scanner and a capacity test for expected traffic.

The Windows production runtime and real-model HTTP flow were tested locally. Docker is not installed on the development machine, so the Linux container build, reverse proxy, TLS and public-host checks remain target-environment validation steps. Do not interpret the supplied configuration as a completed deployment.

## Operations and rollback

- Keep one Uvicorn worker and one application replica. Restarted queued/processing jobs are marked failed with a retry message, not silently resumed.
- History retains previews/results until deleted or quota eviction (1,000 records and 250 MiB active assets). This is not a fixed retention period. Size and protect the disk; SQLite file size can exceed active-asset accounting.
- Uploaded video originals are temporary and removed after processing or startup cleanup. Saved previews, sampled frames, explanations and reports may still contain sensitive media. Backups inherit that sensitivity.
- Stop the service before copying the SQLite database/volume, or use SQLite's supported backup API. Do not copy a live database file alone. Regularly test restoration.
- Preserve the named volume on upgrades; do not run `docker compose down -v` unless intentionally erasing saved data. Keep the previous image and model set for rollback. Rebuild/restart after updates and repeat the smoke checks.
- `.env` is read by Compose; a direct Uvicorn launch does not automatically read it. Export variables explicitly for direct production hosting. For loopback-only local use, the default local mode remains available.

This CPU application with local weights and SQLite should use a persistent container/server deployment. The supplied Compose configuration is not a Vercel serverless deployment.
