# Prospective unseen-method validation

The balanced checkpoint is frozen before acquiring any evaluation images. A deterministic selection of 100 GPEN LFW Roop real/fake pairs tests a manipulation method absent from the training set. All donor and target identities in the previously inspected 1,000 Swappir crops are excluded, including development and test identities. Selected pairs also have mutually disjoint known donor/target identities.

The publisher repository is https://huggingface.co/datasets/Sumsub/Swappir, pinned to revision `02bf824fdd87577979105718d066d30aae780dca`. The card declares CC BY-NC 4.0 and preserves third-party terms; this acquisition is for research evaluation. Only selected ZIP members are fetched through byte ranges, with CRC32 and decoded-image checks. Full archives are not acquired. Image acquisition is capped at 100 MB and combined research datasets at 15 GB. The protocol freezes filenames, checkpoint SHA, threshold, code SHA and evaluation criteria before image acquisition.

Success requires accuracy >=70%, AUROC >=0.75, fake recall >=60% and real recall >=60%, at fixed threshold 0.5. No test data fits a classifier, threshold or confidence policy. Known identity overlap with training and exact stored/original-byte overlap with existing datasets are rejected. This is not a comprehensive near-duplicate or unknown-identity audit.

This is unseen-method evaluation within the same publisher and restoration family, not validation on a fully independent dataset. Unknown OpenForensics identities and pretraining overlap remain unverified. Its results must not be used to tune this same model and then reported as a fresh holdout. A subsequent separate dataset evaluation remains necessary for a broader deployment claim.

Artifacts: `output/research/unseen-roop-20261102/`; acquisition manifest: `data/research/swappir-roop-holdout/manifest.csv`. The pipeline is `scripts/validate_unseen_roop.py`. Focused source/identity selection tests pass; full regression: 83 tests passed, one upstream warning.

## Completed unseen-method evaluation — 2 November 2026

The frozen balanced checkpoint failed the new Roop test: accuracy 49.5%, AUROC .5041, fake recall 5%, real recall 94%, on 100 real/fake pairs forming 100 known-identity groups. Clustered accuracy interval approximately 47.24%–51.5%. All known identities across previously inspected Swappir images and exact stored/original image bytes were excluded. No threshold or weights were adjusted. This is direct evidence that the 79.5% held-out-identity result within SimSwap does not establish unseen-method transfer.

Acquisition completed all 100 pairs but exceeded the original 30-minute acquisition/evaluation deadline. Under the user's continuation request, a separate offline completion verified the original sample selection, code fingerprint, checkpoint fingerprint and overlap checks, then scored cached images with an additional five-minute evaluation budget and no downloads. The original failure is retained in offline-completion.json. Selected image storage was approximately 12.6 MB. See output/research/unseen-roop-20261102/report.md.

Do not integrate this checkpoint as a general authenticity detector. The next substantive training intervention requires multiple manipulation methods with balanced real/fake processing, plus an untouched third-method or separate-dataset evaluation. Roop is now inspected: using any of it for training would require retiring this report as a final holdout and obtaining a new independent evaluation. Source identities and pretraining overlap remain partially unknown. Further threshold or confidence tuning cannot repair this near-chance ranking.
