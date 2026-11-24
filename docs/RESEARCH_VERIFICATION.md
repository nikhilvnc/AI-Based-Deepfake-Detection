# Research foundation verification — 30 October 2026

- Full suite: **47 passed**, 10.65 seconds. One upstream Starlette/AnyIO deprecation warning. API tests required execution outside the restricted sandbox because Windows asyncio's local socket-pair creation blocked inside it.
- Frontend production build: **passed**, Vite 6.4.5, 1,579 modules.
- `scripts/smoke_research.py`: **passed** on 24 synthetic fixtures. CNN trained for one epoch; checkpoint reloaded; 18 held-out crops passed through all four probes, localization extraction, calibration, OOF reliability and test decisions. Results are in ignored `tmp/research-smoke/`; these are not real/fake benchmark results.
- Installed pretrained ViT: forward/backward **passed**; classification shape `[1]`, localization shape `[1,224,224]`; adapter receives gradients, frozen encoder receives none. No external weights downloaded.
- Tests cover source/identity leakage, connected identity groups, deterministic cross-fitting, test-label isolation from fitted models and thresholds, tied-score handling, source bootstrap, probe geometry, CNN gradients and track gaps/ambiguity, alongside existing API/history/video/report tests.

No licensed benchmark training or external dataset evaluation was run. No accuracy improvement, novelty or deployment validation is claimed. App research checkpoint integration, full video research evaluation and automated saved-history retention remain outstanding; see `RESEARCH_PLAN.md`.
