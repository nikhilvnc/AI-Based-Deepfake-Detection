# OpenForensics dataset for VeriTrace

Official source: [OpenForensics v1.0.0, Zenodo record 5528418](https://zenodo.org/records/5528418).
The record API identifies the dataset license as CC BY 4.0. Cite Trung-Nghia Le, Huy H. Nguyen, Junichi Yamagishi and Isao Echizen, *OpenForensics: Large-Scale Challenging Dataset For Multi-Face Forgery Detection And Segmentation In-The-Wild*, ICCV 2021.

## Verified local dataset — 31 October 2026

Acquisition and preparation are complete. The full audit passed for **9,951 samples from 5,010 source images**, using **4.568 GB of the authorized 15 GB** (archives, annotations, selected source images, crops and masks included).

| Split | Real | Fake | Total |
| --- | ---: | ---: | ---: |
| Training | 2,969 | 3,000 | 5,969 |
| Development | 491 | 500 | 991 |
| Calibration | 491 | 500 | 991 |
| Test | 1,000 | 1,000 | 2,000 |
| Total | 4,951 | 5,000 | 9,951 |

Counts are slightly below the caps because eligibility and duplicate-content filtering remove samples. The manifest is authoritative; training code reads only its listed rows. Some reusable crop files from an earlier interrupted preparation remain outside the final manifest and are included in storage accounting.

Audit artifacts: `data/research/openforensics/prepared/audit.json` and `summary.json`. All manifest images decode, masks are binary and aligned, real masks are empty and fake masks nonempty, and recorded source IDs do not cross splits. Five complete downloaded files passed their published MD5 checksums, and **2,390 selected source-image members** passed ZIP CRC32 verification. Identity separation and detector accuracy are not established by these integrity checks. The acquisition/preparation tooling passed the **53-test regression suite** during implementation.

## Storage allocation

The user allocated **15 GB (15,000,000,000 bytes)** for dataset storage. The starter training archive and annotations total **2,948,435,351 bytes (2.948 GB)**. Additional selected validation/test source images and prepared crops/masks are stored locally under the same limit. Exact final storage and face counts are recorded in `prepared/summary.json`.

Selected files:

| File | Bytes |
| --- | ---: |
| Train_part_5.zip | 1,981,870,517 |
| Train_poly.json | 531,466,500 |
| Val.zip (selected members only; full size shown) | 3,120,227,393 |
| Val_poly.json | 121,745,120 |
| Test-Dev_part_2.zip (selected members only; full size shown) | 3,818,459,756 |
| Test-Dev_poly.json | 313,352,360 |
| readme.txt | 854 |

This is a **subset**, not the complete 56.4 GB benchmark. The training archive remains compressed. Validation/test images are retrieved individually with HTTP byte ranges and cached in `selected_sources/`; the full validation/test archives are unnecessary. Preparation reads training members directly and enforces the same 15 GB budget for archives, source images, annotations and derived crops/masks together. Dataset and prepared files live under `data/research/openforensics/`, are ignored by Git, and are excluded from submission archives.

## Reproducible commands

```powershell
.\.venv\Scripts\python.exe scripts/download_openforensics.py --starter-only
.\.venv\Scripts\python.exe scripts/prepare_openforensics.py --remote
.\.venv\Scripts\python.exe scripts/audit_prepared_dataset.py
```

The downloader verifies published MD5 checksums for complete-file transfer integrity. It supports interrupted downloads with `.part` files and range journals. Do not manually rename a partial file: a preallocated file's size does not mean the download is complete. A final archive filename is assigned only after verification. Retain `.ranges.json` files while downloading; they identify the ranges already received. Selected remote members are checked against ZIP-directory CRC32 and recorded with original SHA-256 in the manifest; this does **not** establish the whole remote archive's MD5. Each remote archive index is saved beside its member cache.

Preparation creates `prepared/manifest.csv`, `prepared/crops/`, `prepared/masks/` and `prepared/summary.json`. It refuses to overwrite a completed manifest. Interrupted preparation can be rerun: existing crop and mask pixels are checked against the source before reuse. The audit creates `prepared/audit.json` after checking all rows, images, masks, complete-file MD5 checksums, selected-source CRC32 checksums, and storage. Default per-class caps are 3,000 training, 500 development, 500 calibration and 1,000 test faces; available valid faces may be fewer.

## Protocol and annotations

- Official Train stays in training; official Val is partitioned deterministically by image filename into development/calibration; official Test-Dev is held out as test. No test labels determine model settings.
- Every crop from the same source image has the same `source_id` and split. Exact duplicate source bytes and cropped-image bytes are filtered. The final manifest also passes the existing source/duplicate validator.
- Face boxes and polygons are supplied by the dataset. A 15% crop margin is used; tiny faces (<64 px) and crowd annotations are excluded. Crops are reduced to at most 320 px on the longer side and saved losslessly as PNG. Masks use nearest-neighbor resizing.
- Fake-face polygons are rasterized with Pillow. These are **face-region segmentation annotations, not verified exact changed-pixel masks**. Real crops that overlap fake-face boxes are skipped to avoid contradictory labels. Real masks are empty.
- Original filename, annotation ID, source image SHA-256, dimensions and crop box are retained in the manifest. Unknown identities are left empty, never invented.
- Identity-disjointness, all near-duplicate relationships, generator-specific holdouts and cross-dataset generalization are not established by this subset. Ground-truth crops do not measure the live app's face-detection coverage. Subset performance is not the official full benchmark score.

## First experiment and next comparison

The first from-scratch CNN completed 10 training epochs and evaluation on all 3,982 held-out crops. Test AUROC was 0.6146 and fixed-threshold accuracy 58.10%; no acceptable selective-risk operating point was found. See [baseline results and reproducible commands](BASELINE_RESULTS.md). The full training/extraction regression suite passed 56 tests. The model remains experimental.

The available adapter command for the next comparison is:

```powershell
.\.venv\Scripts\python.exe scripts/train_research.py data/research/openforensics/prepared/manifest.csv --backbone vit_adapter --augment --epochs 10 --output models/research/openforensics-adapter.pt
```

Training is separate from dataset acquisition. The first experiment does not validate deployment; pretrained comparisons and external evaluation remain necessary. The installed ViT's original deepfake-training provenance must also be audited before claims about unseen data.
