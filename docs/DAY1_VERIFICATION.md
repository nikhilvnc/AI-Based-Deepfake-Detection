# Day 1 verification — 29 October 2026

## Completed

- React production build: Vite 6.4.5, successful.
- npm dependency audit after Vite patch: zero vulnerabilities reported.
- Backend tests: 9 passed. One upstream Starlette/AnyIO deprecation warning.
- Live HTTP health check: 200; checkpoint files available.
- Browser verified: image selection, upload, queued/processing states, completed result, original-image preview and face box.
- Actual model test: public scikit-image astronaut portrait, 512 x 512, one detected face, maximum fake-class score approximately 3.5/100, 11.01 seconds including initial model loading. This sample is a smoke test only; it does not establish accuracy, calibration, or generalization.
- Model runtime: PyTorch 2.6.0+cpu with safetensors and fixed model revision. Model loaded successfully without GPU.

## Sample provenance

`data/samples/astronaut.png` downloaded from https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png . Public-domain NASA photograph of Eileen Collins, documented at https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut . Kept under ignored local data, not a training dataset.

## Remaining work

- Validate detector against licensed genuine/manipulated development examples and a separate test set. No accuracy claims or authenticity confidence are available yet.
- Day 2: attribution, stronger quality presentation, error analysis and threshold validation.
- Day 3: short-video support and sampled-frame timeline.
- Day 4: reports, persistent local history, optional stability probes.
- Day 5: broader verification, demonstration and submission documentation.
