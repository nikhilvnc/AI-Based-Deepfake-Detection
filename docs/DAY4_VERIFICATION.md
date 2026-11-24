# Day 4 implementation

## Delivered

- Transactional SQLite history: saved metadata, resized previews, sampled frames and attribution assets survive fresh connections and server restarts.
- History pagination, reopen, and separate permanent delete action with inline confirmation. Closing the current view no longer deletes the saved record.
- PDF / JSON downloads with model revision, uploaded-byte SHA-256, score interpretation, evidence, quality, video coverage and explicit research limitations.
- Optional score/attribution sensitivity under JPEG quality 75 and 50% downscale/restore. One highest-scoring face only, fixed detector crop. Stable predictions can still be wrong.
- Storage failure preserves the live result and reports an unsaved-history warning. Saved binary evidence has a 250 MB logical cap.

## Automated verification

- 35 backend tests pass, including history roundtrip/replace, persisted assets, cascade deletion, PDF and JSON endpoints, export restrictions, failed-report generation, form options, flat-map similarity handling and storage-failure fallback.
- One upstream Starlette/AnyIO deprecation warning remains.
- Frontend production build passes.

## Limits

The pretrained detector, false-alarm limitation under encoding, uncalibrated scores and Inconclusive verdict policy are unchanged. The optional check measures sensitivity; it does not train or improve the model. Representative licensed real/deepfake datasets are still required for validation.

Local history is unencrypted and should remain on the user's device. Only derived visual evidence is retained; original video inputs are deleted after processing. Copies of downloaded reports are outside history deletion.

## Live verification

- Actual image + optional sensitivity analysis completed in 30.45 seconds including model startup.
- Original score approximately 3.5/100; JPEG-75 score 2.4/100; 50% downscale/restore score 72.0/100. Maximum shift 68.47 score points. Positive-map cosine values approximately 0.575 and 0.534. These illustrate sensitivity, not calibrated reliability.
- The PDF downloaded through the browser. Its revised three-page layout was rendered with Poppler and every page was visually inspected: overview, visual evidence, diagnostics/provenance. Text extraction also confirmed the sensitivity results.
- After a real server process restart and browser reload, the history entry remained available and reopened with preview, attribution, and sensitivity results intact. No re-inference was needed.
- A sample report from this public portrait analysis is saved under `output/pdf/day4-sample-report.pdf`. It is an integration example, not an authenticity certificate.
- Browser verified the inline permanent-deletion prompt and Cancel action; the public portrait record was retained. Actual cascading deletion is covered by automated tests.
