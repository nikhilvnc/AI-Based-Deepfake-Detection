# Manuscript readiness — 4 November 2026

## Author review preparation — 25 November 2026

An editable [Word review copy](../output/journal-review-20261125/Deepfake_detection_author_review.docx) now packages the preserved scientific manuscript with the existing structured abstract, six readable table panels, two original aggregate figures and an author-completion section. On 25 November the user explicitly chose to keep the manuscript journal-neutral and supplied the author order: Vadla Nikhil Chandra, Thalugula Trishank, Prashanth Kummari, Aiswarya Panda. Affiliations, corresponding-author details and declarations remain unconfirmed. No public release or submission is inferred. The original manuscript and frozen results remain unchanged.

The independent verifier was rerun into `output/research/journal-final-verification-20261125/`: all 144 absolute metric tables and 12 primary intervals reproduced from 125,712 score-or-failure records at tolerance 1e-10. Nine evidence-source hashes, the manuscript hash and three verified table blocks also matched their original ledger. The review-copy builder checks preservation of every original table cell. This is renewed artifact verification, not additional model inference or new empirical evidence.

The current SN Computer Science author guidelines were checked again on 25 November 2026 before the user chose a journal-neutral copy; that check does not select a journal. The closest IEEE paper still did not expose full text through the available web retrieval. Final journal selection, affiliations/correspondence, actual declarations, the full-text comparison, final bibliography/figure formatting and a permitted reproducibility release remain open.

The [journal-neutral manuscript draft](JOURNAL_MANUSCRIPT_DRAFT.md) contains an abstract, introduction, targeted related work, methods, measured results, discussion, limitations, conclusion, references and frozen thresholds. The draft reports the completed RQ1/RQ2 study; it does not add new experiments, tune on the final holdout or claim established novelty.

## Completed for this draft

- Main experiment completed under the preserved final freeze, with no outcome-driven model/threshold change.
- All 144 metric tables and 12 primary intervals independently reproduced; preparation failures and all eligible records retained.
- Baseline and primary-effect tables populated directly from saved metrics, with a numeric evidence ledger.
- Two inspected PNG/SVG figures available, explicitly separating seed range from sampling intervals.
- Data roles, source history, original-guided crop preparation, known-group uncertainty, measured CPU settings and external limitations stated.
- Dataset and method references linked to primary sources. The DeepfakeTIMIT and VidTIMIT required citations are included.
- No unsupported ethics approval, funding, conflict-of-interest, public repository or authorship statement filled in.

## Outstanding before submission

| Item | What remains | Effect on current draft |
| --- | --- | --- |
| Author review | Confirm interpretation, text, authors, affiliations and corresponding author | The scientific text is a working draft, not an author-approved submission |
| Target journal | Choose from the verified [target assessment](JOURNAL_TARGET_REVIEW.md), including paid OA; SN Computer Science is provisional, PLOS One an alternative | Scope, fees and initial formatting checked; target selection and acceptance remain unresolved |
| Closest ITT 2025 paper | Obtain and inspect full text for DOI 10.1109/ITT69610.2025.11352938; author metadata and pages are now verified from publisher-deposited Crossref data | Do not assert that it lacks paired uncertainty or fixed-threshold reporting; no first-ever claim |
| Literature finalization | Expand/update targeted comparison as required by the selected journal and verify final bibliographic style | Current review is targeted, not systematic |
| Declarations | Authors must supply actual funding, conflicts, contributions, and any applicable institutional ethics/consent determination | No default "none", "exempt" or approval number is invented |
| AI-assistance disclosure | Authors must review the [provisional disclosure](JOURNAL_TARGET_ADAPTATION.md) against actual assistance and the selected journal's policy | Draft wording is available; author accountability and final declarations are not certified |
| Data/code availability | Prepare a permitted public archive/repository, or state the actual access route and restrictions | Local artifacts are not described as publicly released |
| Distribution review | Retain dataset notices and attribution; confirm permitted identifiers/predictions/code for any public package | The draft figures contain aggregate measurements, not transformed face images |
| Submission format | Convert to the journal's template and inspect rendered tables/figures after journal selection | Markdown and PNG/SVG provide an editable source package |

No additional model training or optional augmentation experiment is automatically required to report the completed RQ1/RQ2 evidence. If the eventual journal requires a specialist baseline, further external domains or RQ3, specify a separate prospective experiment and its data roles. The current external set is now inspected and must remain labeled as such.

## Verification and literature record

The manuscript's [revision-2 evidence ledger](../output/research/journal-manuscript-revision-20261104/evidence-ledger.json) records source hashes, JSON metric locations and table values. The [original ledger](../output/research/journal-manuscript-20261104/evidence-ledger.json) remains bound to the preserved first draft. `scripts/prepare_journal_manuscript_evidence.py` populated the original tables; `scripts/revise_journal_manuscript_citation.py` archives that draft and verifies the nine original source hashes and unchanged table blocks before correcting reference 10 and the ledger link. Neither stage runs models or changes the original experiment.

A [structured abstract, local cover-letter draft and disclosure starting point](JOURNAL_TARGET_ADAPTATION.md) are prepared for the provisional target. No manuscript, letter or payment has been sent. The [journal assessment](JOURNAL_TARGET_REVIEW.md) records verified policies and unresolved scientific fit questions.

Primary-source pages checked on 4 November 2026 include the OpenForensics ICCV page, DeepfakeTIMIT repository record, VidTIMIT author page and the author manuscript records for DeepfakeBench, Pirogov/Artemev, DPL, GenD, ResNet and ViT. The IEEE ITT 2025 publisher record was found, but direct retrieval again failed with HTTP 418; its full-text comparison remains open. This access failure is a literature gap, not a reason to alter completed results or invent a novelty claim.
