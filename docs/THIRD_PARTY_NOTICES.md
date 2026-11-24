# Third-party components and demo provenance

- Whole-image AI-generation mode uses Ateeqq/ai-vs-human-image-detector (SigLIP), Apache-2.0 as declared in its model card, pinned to 60e82406916921b823616bee33397baab38af3f0. It is not trained by this project. Its model card reports overfitting concerns. Download provenance and checksums are stored beside local weights; publisher-reported accuracy is not VeriTrace accuracy.

- The detector checkpoint is provided by dima806 on Hugging Face and declares Apache-2.0 in its model card. It is a pretrained ViT fine-tune, not a model trained for this project. Model and training-data limitations remain applicable.
- Transformers, PyTorch, OpenCV, Pillow, NumPy, FastAPI, ReportLab, React, Vite and Lucide supply application/runtime functionality. Their respective upstream licenses apply; installation preserves their package notices. Dependency versions are listed in the lockfiles.
- Python's standard `sqlite3` module is used for local history.
- The astronaut portrait is a public-domain NASA image of Eileen Collins distributed by scikit-image. It is included only as an integration fixture, with source attribution in `DAY1_VERIFICATION.md` and `PROJECT_REPORT.md`.
- The demo video is a local montage derived from that portrait with a small pan and a no-face section. It is not a labeled deepfake or an evaluation dataset.
- Optional Google Fonts stylesheet requests come from the existing interface; system fonts are used when offline.
- No research datasets, private uploaded media, history database, model weights or installed dependencies are included in the source submission archive. Dataset access terms must be checked separately before research use.
