# Day 2 implementation — 29 October 2026

## Delivered

- Actual pretrained-detector occlusion attribution: 16 regions per face, batches of four, signed fake-score changes.
- Original crop / attribution overlay switch, per-face selection, relative-strength legend, and measured explanation.
- Blank attribution when positive score drops are negligible; attribution errors do not discard successful detector scores.
- Quality panel with original face dimensions, standardized edge detail, brightness, extreme-pixel fractions, and explicit heuristic warnings.
- Ephemeral evidence endpoints that expire/delete with the analysis and are not serialized into job JSON.
- Offline evaluation CLI with AUROC, confusion counts, F1 and coverage; checks source leakage and exact duplicate content.
- Production frontend build succeeds. Backend suite: 17 tests passed, with one upstream Starlette/AnyIO deprecation warning.
- Live browser smoke test on the public astronaut portrait: one face, fake-class score ~3.5/100, 13.8 seconds including model startup and attribution. Strongest positive occlusion drop: 2.56 score points at row 4, column 3. Quality warning: original face is 95 × 95 px.
- Browser verified completed-state rendering, evidence navigation, original/overlay toggles, and actual overlay loading. No detector effectiveness is inferred from this public portrait.

## Validation limit

No labeled deepfake development/test set was available in this workspace. The public astronaut image establishes pipeline integration only. Detection thresholds and confidence calibration remain pending; all scored inputs return Inconclusive. No detection-performance or novel-method claim is made.

See `MODEL_CARD.md` for exact attribution and quality rules, and `README.md` for evaluation commands. Use source-disjoint and preferably identity-disjoint licensed data before selecting thresholds; never optimize on the final test set.
