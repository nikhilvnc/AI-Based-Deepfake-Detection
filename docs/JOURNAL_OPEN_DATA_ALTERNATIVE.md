# Direct-download external dataset — 3 November 2026

The user requested an alternative to waiting for FaceForensics++ access. **DeepfakeTIMIT higher_quality, paired with VidTIMIT originals, replaces the approval-gated candidate in the prospective plan.** This changes the data source, not the adopted RQ1/RQ2 image-degradation study. Earlier FF++ plans and metadata audits remain preserved as historical artifacts.

## Verified access and selection

The author-released [DeepfakeTIMIT archive](https://zenodo.org/records/4068245) downloaded successfully without an account or approval request. Its 226,611,200 bytes match the publisher MD5 `79b5dcee896ab825db43f1dfbdc8fdb5`; the locally recorded SHA-256 is `9291bb413e0998484a3fbd7f875a3ec08f33093a6056dbcd746dfcf311650b59`. The [local acquisition audit](../data/research/deepfaketimit/acquisition.json) preserves the archive inventory and author README.

The inspected archive contains 320 higher-quality and 320 lower-quality AVI files. Use **all 320 higher-quality source utterances**, with one center frame each, and the corresponding 320 real frames. The authors describe 32 subjects in 16 swap pairs. Our filename graph confirms 16 connected groups when both quality variants' known links are included. The README's total of 620 is inconsistent with the actual 640-file AVI inventory; use verified inventory counts.

Original recordings are available directly from the [VidTIMIT author page](https://conradsanderson.id.au/vidtimit/) and its linked [Zenodo record](https://zenodo.org/records/158963). The acquisition worker requests only ZIP directories and the selected center-frame members, processing one subject archive at a time. It checks exact HTTP ranges, each member's CRC32, image decoding and local SHA-256. This **does not verify full original-archive MD5**, because the complete ZIPs are not downloaded. Publisher checksums remain recorded.

The repository metadata identifies CC BY-NC-ND 4.0 for these releases; retain the author notices and citations. Use prepared derivatives locally for this academic evaluation and do not package or publish transformed media as freely redistributable project assets. This is directly downloadable research data, not an unrestricted open-source software license.

## Preparation and current artifacts

Acquisition and preparation are complete: 320 real and 320 fake center frames passed decoding/fingerprint verification. The [frame verification](../output/research/journal-open-holdout-v1-20261103/verification.json) found no exact-byte overlap with the audited source assets. This is not an exhaustive near-duplicate or cross-dataset identity audit. No deepfake classifier has scored these images.

Fixed crop preparation retained **300 real and 300 fake crops**. Twenty source utterances have different real/fake frame counts, so the predefined alignment rule marks both members as crop-preparation failures: 20 real and 20 fake records remain explicit in the 640-row manifest. Coverage is **93.75% per class**, and all 16 subject-pair groups retain prepared crops. No additional face-detection failures occurred among aligned pairs. The [crop verification](../output/research/journal-open-holdout-v1-20261103/crop-verification.json) reproduced all 600 crops pixel-for-pixel from the stored baseline frames and frozen boxes, and confirmed identical geometry/eligibility within each pair.

Use the [new prospective sample-plan amendment](../output/research/journal-open-holdout-v1-20261103/sample-plan.json) together with the subsequent [verified crop binding](../output/research/journal-open-holdout-v1-20261103/crop-binding.json). The frame manifest and crop manifest remain separate, so preprocessing exclusions cannot disappear from reporting. Neither artifact enables final evaluation.

- [Acquisition implementation](../scripts/acquire_deepfaketimit.py)
- [Matched-frame preparation](../scripts/prepare_deepfaketimit_inputs.py) and [pre-inference preparation binding](../data/research/deepfaketimit/prepared-inputs/preparation-plan.json)
- [Frame verification and prospective sample-plan amendment](../scripts/verify_deepfaketimit_inputs.py)
- [Prospective original-guided crop rule](../research/configs/journal_open_holdout_preparation_v1.json) and [crop implementation](../scripts/prepare_journal_fixed_crops.py)
- [Crop manifest, including failures](../data/research/deepfaketimit/fixed-crops-v1/manifest.json), [preparation report](../data/research/deepfaketimit/fixed-crops-v1/report.json) and [crop verification command](../scripts/verify_journal_fixed_crops.py)

The frame rule is fixed before classifier inference: the numeric middle original frame and the decoded zero-based middle fake frame, both using floor(n/2). No favorable frame or subject is selected from detector scores. Frame counts and image dimensions must match for the crop stage; otherwise both pair members receive explicit preparation failures.

The crop rule uses the pinned existing YuNet face detector **only on the original frame**: score threshold 0.9, NMS 0.3, minimum box side 40 pixels, exactly one qualifying face, and a 20% margin on each side clipped to image bounds. The same box is applied to both real and fake. Save native RGB lossless crops; later apply the common 224-pixel bilinear canvas and the frozen degradation recipes. Neither face detection nor crop selection is repeated after degradation. This uses available paired originals to control geometry; it is not a standalone upload-preprocessing accuracy experiment.

Ten targeted tests passed across metadata grouping, deterministic center selection, fixed boxes, invalid/ambiguous detections and a pipeline fixture. The fixture confirms that fake frames never guide crop selection and both members of an ineligible pair remain in coverage reporting. The Windows test also passed with its default temporary-directory configuration after accommodating long paths.

## Why this choice and its limits

| Candidate | Finding | Decision |
| --- | --- | --- |
| DeepfakeTIMIT + VidTIMIT | Direct author downloads; known subject pairs; modest storage | Selected for a bounded external image study |
| RTFS-10K | Ungated author release; full metadata joins the two generators into one known component | Not suitable for the planned independent-group bootstrap |
| WildDeepfake | Author repository still requires a usage agreement | Does not remove the access workflow |
| SWAN-DF | Zenodo files are restricted | Does not remove the approval wait |

The RTFS result is a local metadata analysis, not a claim from its authors: 9,772 successful generated files form one connected donor/photo/original-video graph across both generators. The uniface-only graph has two groups, with 4,894 of 4,897 files in one. We did not cut this graph into artificial independent samples. See [the reproducible audit](../scripts/audit_rtfs_candidate.py), [audit result](../output/research/open-holdout-search-20261103/rtfs-audit.json) and [author dataset card](https://huggingface.co/datasets/kontur-ai/rtfs-10k). The access findings come from the [WildDeepfake author repository](https://github.com/xingjunm/wild-deepfake) and [SWAN-DF release](https://zenodo.org/records/8365616).

**Sixteen subject-pair groups are a small external sample.** Neither 640 frames, 12 processed versions nor three fitted seeds create additional independent groups. This dataset cannot support a promise of five-percentage-point class-rate precision, modern in-the-wild robustness or universal detection. It uses an older face-swap generator and controlled recordings. Real JPEG frames and encoded fake videos also differ in their preparation history; converting both to PNG does not remove that potential confound. Cross-dataset identities and encoder pretraining overlap remain unknown.

Keep the 512-group reused source selection unchanged. The nominal eligible total becomes 1,746 images (1,106 reused source plus 640 external frames) and 12 primary comparisons; 1,706 have prepared inputs after the recorded crop failures. At the development pilot's observed wall time, the conservative nominal projection is about 104.5 minutes, with the two-hour inference cap retained. This is a feasibility projection, not controlled CPU latency. Acquisition verification and frozen face crops are now complete. Final evaluation still requires further duplicate screening, the executable failure-aware evaluation runner, descriptive cross-domain contrasts, controlled CPU timing and final protocol/code/environment bindings. No accuracy result or journal-acceptance claim is implied by obtaining the data.
