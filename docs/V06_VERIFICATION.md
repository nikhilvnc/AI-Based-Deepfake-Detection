# VeriTrace v0.6 verification

Completed 2 November 2026 in the prepared Windows workspace.

- Full backend regression: **95 passed**, one existing Starlette/AnyIO deprecation warning, 49.61 seconds. Restricted-sandbox runs stalled on local event-loop/socket access; the completed run used the authorized normal host environment.
- After final PDF/history adjustments: **17 focused tests passed**, same upstream warning.
- Production frontend: Vite build passed. Both model files and dependencies passed `scripts/doctor.py`.
- Browser: selected a public NASA fixture, uploaded it in whole-image mode, ran real inference and saw the actual score, sensitivity plot and heatmap. Verified research-table values and reopened the targeted audit from history after restarting the server. Mode badges distinguish AI-image from facial-image records.
- Screenshot: `docs/v06-browser-result.jpg`, captured from the actual running app.
- PDF: `output/pdf/v06-whole-image-report.pdf` rendered to two A4 pages and visually inspected. Whole-image attribution, sensitivity table and model limitations fit without clipping. This is a public-fixture demonstration report, not a performance result.
- Cold browser upload: 21.76 seconds, whole-image original score .2360125631. Warm targeted-audit run: 14.09 seconds. Facial run: 8.78 seconds. These are individual observations, not p50/p95 benchmarks. The warm and cold runs cannot establish a policy speedup.
- Whole-image probes on the public genuine-source image changed substantially: blur produced an AI-class output around .999. The app surfaced the class flip and elevated review priority. This confirms sensitivity diagnostics function; it also demonstrates a model failure under degradation.
- Real targeted audit computed the worst-shift (blur) map with cosine about .646. It did not change the base classification score or claim calibrated confidence.
- Both image routes returned downloadable PDFs and stored their evidence. Machine-readable smoke outputs are under `output/research/v06-smoke/`. These are integration fixtures, not independent detection benchmarks.
- The final background server binds only to `127.0.0.1:8000`. Restart with `Start VeriTrace.cmd` after reboot. Logs are under `tmp/veritrace-v06.*.log`.

The new whole-image evaluator's CLI was checked. A representative labeled AI-generation benchmark, calibration fit, targeted-versus-full policy study, and journal novelty assessment have **not** been completed. Existing facial research failures are retained in the dashboard and solution document. No new accuracy improvement, reliable confidence percentage or external deployment is asserted.
