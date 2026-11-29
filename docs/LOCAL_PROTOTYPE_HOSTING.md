# Vercel frontend with a local prototype backend

The frontend is hosted at https://veritrace-deepfake-detection.vercel.app/.
The production deployment uses branch `codex/vercel-hosting`. Keep Vercel Authentication enabled for **all deployments and domains**: the server-side gateway relies on that access boundary. Do not disable protection or issue unrestricted sharing links. A share link grants access to the shared prototype workspace, including its history and deletion operations.

Requests travel through Vercel and Cloudflare HTTPS to a backend bound only to `127.0.0.1:8001` on this laptop. Models and SQLite stay local, but uploaded media passes through those providers. This is a demonstration setup, not an always-on hosting service.

## Local files and processes

- `.env.prototype`: generated backend credentials and settings, excluded from Git. Do not publish its contents.
- `data/prototype/history.sqlite3`: prototype history; existing `data/history.sqlite3` is separate and is not exposed by this setup.
- `tmp/tunnel/`: verified official Cloudflare executable, process IDs and logs; excluded from Git.
- Vercel server-only variables: `LOCAL_BACKEND_URL`, `LOCAL_BACKEND_AUTH` (sensitive), and `LOCAL_BACKEND_ORIGIN`. Never prefix credentials with `VITE_` or put them in browser code.

The deployed gateway strips browser cookies and authorization headers before inserting its own backend credential. It rejects cross-site requests and only forwards to a configured HTTPS `trycloudflare.com` origin. The backend independently requires authentication and checks its configured Host and Origin.

## Start and stop

Run from the project root in PowerShell:

```powershell
.\scripts\start-prototype.ps1
```

This requires the existing `.venv-production`, built frontend, downloaded models and `tmp/tunnel/cloudflared.exe`. Initial setup used the official Cloudflare GitHub release with its SHA-256 digest verified. Both processes run with hidden windows; inspect `tmp/tunnel/backend-error.log` and `tmp/tunnel/tunnel-error.log` for failures.

Cloudflare Quick Tunnels assign a new HTTPS hostname after a restart. Update the project's **production** `LOCAL_BACKEND_URL` to that URL and redeploy the `codex/vercel-hosting` branch. The other variables remain unchanged unless `.env.prototype` is regenerated. Ask the assistant to reconnect the tunnel if you want this update performed through the connected Vercel tools. Do not paste the credential file into chat.

To stop the prototype:

```powershell
.\scripts\stop-prototype.ps1
```

The stop script checks recorded process identities before terminating the prototype processes. Stopping during analysis interrupts that job; restart recovery marks it failed. The separate local app on port 8000 is unaffected.

## Limitations

Keep the laptop awake, online and running both processes during a demonstration. There is no auto-start at login, automatic tunnel reconnection to Vercel, or uptime guarantee. Quick Tunnels are temporary development endpoints. Sharing access permits viewing all prototype history; there are no separate user accounts in the application.

The Vercel prototype limits images and videos to 3 MB each, leaving room for multipart overhead. A 6 MiB test video was rejected by the upstream gateway with HTTP 413. The local website retains 10 MB images and 50 MB videos. Requests time out after two minutes with a retry message if the backend/tunnel is unavailable. This is a transport limit, not a model restriction.

References: [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/), [Vercel Routing Middleware](https://vercel.com/docs/routing-middleware).
