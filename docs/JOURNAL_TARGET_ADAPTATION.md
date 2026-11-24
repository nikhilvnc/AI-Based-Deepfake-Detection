# Provisional SN Computer Science preparation — 4 November 2026

Prepared for author review following the [journal target assessment](JOURNAL_TARGET_REVIEW.md). No target selection or submission is implied. The journal-neutral manuscript and frozen experiment remain the scientific source.

## Candidate structured abstract

**Purpose:** To quantify how JPEG compression, resizing and blur affect facial deepfake detection across a reused source domain and an independently sourced external domain, distinguishing score ranking from decisions at fixed thresholds.

**Methods:** Frozen ImageNet-initialized ResNet18 and ViT-B/16 encoders were paired with linear classification heads fitted using three seeds and matched source-development budgets. Evaluation covered 1,106 OpenForensics crops from 512 known source groups and 640 DeepfakeTIMIT/VidTIMIT frame records from 16 connected subject-pair groups. Fixed preparation retained 600 external crops and recorded 40 failures. Twelve processing conditions were evaluated using raw-logit AUROC, source-calibration thresholds, paired group bootstrap and separate head-seed variability. CPU latency was measured independently.

**Results:** Source baseline AUROC was 0.9409 for ResNet18 and 0.9723 for ViT-B/16; external AUROC was 0.4277 and 0.4491. Both configurations classified every usable external baseline crop as real, yielding zero fake recall and 50% balanced accuracy. All six primary source-domain degradation effects were negative with family-adjusted intervals below zero. External ViT AUROC increased under resizing and blur while fake recall remained zero at the frozen thresholds.

**Conclusion:** Processing effects depended on the evaluated configuration and domain. Ranking improvements did not necessarily restore fixed-threshold detection. Conclusions are limited to the tested configurations, an older external generator and 16 known subject-pair groups, with unresolved identity and pretraining overlap.

**Keywords:** facial deepfake detection; dataset shift; image degradation; frozen features; paired evaluation; CPU inference.

## Cover-letter content for author review

Dear Editors,

We present the manuscript “AI-Based Facial Deepfake Detection under Dataset Shift and Image Degradation: A Controlled Empirical Study” for consideration as an Original Research article.

The study evaluates two CPU-feasible frozen-feature detector configurations under paired JPEG, resizing and blur conditions. Its principal finding is a distinction between ranking and operational detection: strong reused-source ranking does not transfer to the selected external crops, and some processing-induced ranking improvements leave external fake recall at zero under unchanged source-selected thresholds.

The manuscript reports connected-group uncertainty, separate head-fitting variability, preparation coverage and controlled CPU cost. The final protocol was frozen before external classifier inference, and the saved metrics and primary intervals were independently recalculated. We position the work as a bounded empirical evaluation, with explicit limitations concerning the older external generator, 16 connected subject-pair groups, unknown identities and differing preparation histories. We do not claim a new detector or superiority over specialist methods that were not evaluated.

We consider the subject relevant to the journal's computer-vision and computer-forensics readership. The contribution is the documented relationship between paired processing effects and fixed-threshold failure within this restricted setting.

**Author completion required before use:** add corresponding-author details and only those originality, simultaneous-submission, author-approval, funding and competing-interest statements that the authors can truthfully confirm. This is local draft content and has not been sent. Full-text assessment of the closest ITT 2025 study remains necessary before finalizing the contribution argument.

## AI-assistance disclosure starting point

This project used an AI coding assistant, Codex, to assist with implementation of evaluation and verification scripts, inspection of experiment artifacts, reference checking, and manuscript drafting. Experimental predictions were produced by the locally executed study code, rather than generated as prose responses by the assistant.

**Before use:** the authors should check this description against actual use, add any required tool/model/version details that are known, and complete their accountability and review statement only after performing that review. Do not relabel this work as copy editing alone or claim completed human verification that has not occurred.

## File preparation notes

The current editable source is Markdown, with aggregate figures in PNG and SVG. After target selection, convert to the journal's accepted manuscript source format and inspect all rendered pages. Preserve full-precision result artifacts, keep manuscript values rounded consistently, and use the same figure data. Supply author identity, affiliations, correspondence, actual declarations and a permitted data/code-access statement. No public repository or ethical approval is invented here.

Policy basis: [SN Computer Science submission guidelines](https://link.springer.com/journal/42979/submission-guidelines). The abstract and scientific argument above are derived from this project's verified findings.
