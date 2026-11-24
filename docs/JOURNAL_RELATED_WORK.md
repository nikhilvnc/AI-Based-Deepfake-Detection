# Closest-study comparison — 3 November 2026

Scope: targeted review for the questions in [JOURNAL_SCOPE_REVIEW.md](JOURNAL_SCOPE_REVIEW.md), not a systematic literature review. No journal has been selected (confirmed by the user). Relevant methods, experimental sections, tables and available supplements were inspected in four full-text manuscripts. One close IEEE paper could only be reviewed through its publisher-indexed abstract. No conclusion below asserts that unmentioned methods are absent from all prior work.

## Evidence matrix

| Study and inspected source | Established overlap | Implication for this project |
| --- | --- | --- |
| [DeepfakeBench, arXiv v2 / NeurIPS 2023](https://arxiv.org/html/2307.01426v2), sections 3.2, 4.1–4.3 and A.3 | Standardized preprocessing, frame-level detector comparisons, transfer across datasets/manipulations, augmentation and backbone/pretraining analyses. Its augmentation analysis includes compression, scaling and blur. | Neither a common evaluation pipeline nor a CNN/Transformer comparison is a new contribution. Match supervision and selection budgets; distinguish our frozen-feature configurations from its trained detectors. |
| [Evaluating Deepfake Detectors in the Wild, v2 / ICML 2025 DataWorld workshop](https://arxiv.org/html/2507.21905v2), sections 3.3 and 4.1–4.4, Tables 1–2 and Figure 7 | Image-level face-swap evaluation across portrait sources, real-image false alarms, JPEG severity, downscaling and GPEN enhancement. Section 3.3 excludes blur from that deterioration study. It emphasizes AUROC over default-threshold comparisons. | Swappir degradation failure is already studied. A bounded extension must specify paired within-image effects, independent-source uncertainty and frozen class-specific operating points. Adding blur alone is insufficient novelty. |
| [GenD, arXiv v4, 11 May 2026](https://arxiv.org/html/2508.06248v4), sections 3, 4.4, 4.6, Figure 5 and supplementary material | Foundation-encoder adaptation, paired real/fake training, 14 evaluation datasets, JPEG/blur/resize tests and five training seeds. Figure 5 reports video-level AUROC and seed variability. | Our proposed three degradations and multiple seeds are already established. Image-level paired group intervals and CPU accounting are possible differences in emphasis, not proof of originality. Our simple frozen-feature classifier is not a GenD reproduction. |
| [DPL, arXiv v1 / ACCV 2024](https://arxiv.org/html/2410.07633v1), sections 3 and 4.1–4.3, Tables 1–4 | A trained progressive detection method evaluated across compression quality, manipulation types and external datasets under random JPEG compression. | Joint quality/transfer evaluation is not new. Our contribution would be an analysis of measured processing effects, not a replacement for DPL's learned method. The author manuscript was inspected because the CVF endpoint returned an access error. |
| [A Comparative Study of Deepfake Image Detection Models Across Public Datasets: Performance, Robustness, and Generalization, ITT 2025](https://ieeexplore.ieee.org/abstract/document/11352938), DOI 10.1109/ITT69610.2025.11352938 | Publisher-indexed abstract names five configurations, FF++, Celeb-DF and DFDC Preview, with accuracy/AUC, compression and cross-dataset comparisons. | Very close topical overlap. Full-text methods, uncertainty analysis and experimental independence remain unverified; do not assert that this paper lacks them. Direct publisher retrieval failed; focused title/DOI searches did not yield a verified open author manuscript. |

## Contribution decision

Proceed as a **bounded empirical replication and extension**, not a new architecture or a claim of improved robustness. The proposed evidence package is:

1. A reproducible, symmetric processing grid on fixed facial crops, preserving the same source samples across every condition.
2. Original and degraded raw-logit AUROC, alongside false-positive rate and fake recall at source-selected frozen thresholds.
3. Within-domain paired metric changes with connected-source/identity bootstrap intervals, and clearly descriptive comparisons of those changes across domains.
4. A transparent account of inspected versus fresh holdouts, failures, pretraining uncertainty, training-seed variability and measured CPU cost.

These are candidate points of differentiation. They are not independently novel statistical methods. In particular, a restored face-swap subset is not a controlled test of restoration unless the same underlying images are available both before and after restoration. Comparing OpenForensics with GPEN-processed Swappir cannot isolate the causal effect of GPEN or dataset shift.

## Claims and submission boundary

Defensible eventual claim: “We quantify how selected detector configurations respond to specified processing operations within the evaluated facial-manipulation domains, using paired analysis and documented source grouping.” Write the actual conclusion only after the experiment.

Do not claim first-ever cross-domain degradation evaluation, universal robustness, a new detector, superiority over published systems without matched evaluation, or journal acceptance. The selected five papers are not an exhaustive novelty search. Full-text comparison with ITT 2025 and fit with a selected journal remain open; code and protocol development can continue without treating those gaps as resolved.

See [JOURNAL_PROTOCOL.md](JOURNAL_PROTOCOL.md) for concrete design choices and what must be bound before final holdout inference.

## Bibliographic follow-up — 4 November 2026

Publisher-deposited [Crossref metadata](https://api.crossref.org/works/10.1109/ITT69610.2025.11352938) confirms the ITT paper's authors as Omar Abuzaghleh, Anas Arram and Thaeer Kobbaey, pages 288–292. The raw response is preserved in `output/research/journal-fit-review-20261104/itt-crossref.json`. Manuscript reference 10 is corrected in a separately recorded revision; this resolves bibliographic metadata only. Full-text access and precise contribution comparison remain pending. The [journal target review](JOURNAL_TARGET_REVIEW.md) records the follow-up and provisional fit assessment for the now-completed experiment.
