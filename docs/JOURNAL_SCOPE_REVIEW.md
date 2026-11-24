**Journal scope review — 3 November 2026**

Project: AI Based Deepfake Detection (VeriTrace).

Assessment: suitable for a focused empirical research study; the existing project is a research foundation, not a submission-ready journal paper. Novelty is not established. This review inspected selected code, experiment records and primary literature; it did not rerun models or perform a systematic literature review.

**Recommended working title and question**

Working title: *AI-Based Facial Deepfake Detection under Dataset Shift and Image Degradation: A Controlled Empirical Study*.

Main question: How do JPEG compression, resizing and blur affect the detection performance of selected AI models on familiar and unfamiliar facial-manipulation datasets?

The title remains directly connected to the project. It describes evaluation rather than promising improved robustness or a new architecture. The exact title and contribution should be finalized after reviewing the closest full papers and choosing a target journal.

Supporting questions:

1. How do the selected detector configurations compare on held-out source data and independently sourced facial-manipulation data?
2. How much does each processing operation change performance within each domain, and is the change different across domains?
3. Does a fixed, class-balanced processing-augmentation recipe improve external performance relative to its matched training control?

RQ3 is a confirmatory extension of an already inspected pilot, not an untouched hypothesis discovery. It may be omitted if the journal accepts a sufficiently differentiated evaluation study and compute is limited. No favorable outcome is assumed.

**Literature boundary**

Generic CNN/Transformer comparison, compression robustness and cross-dataset testing are established topics. An IEEE publisher-indexed record already lists *A Comparative Study of Deepfake Image Detection Models Across Public Datasets: Performance, Robustness, and Generalization*, ITT 2025, DOI 10.1109/ITT69610.2025.11352938. Its indexed abstract describes model comparison, compression and cross-dataset testing. The full IEEE page could not be fetched directly during this review; full-text comparison is still needed. [Publisher record](https://ieeexplore.ieee.org/abstract/document/11352938).

DeepfakeBench motivates common preprocessing and evaluation protocols; standardized model comparison alone is therefore not a new contribution. [Original paper](https://arxiv.org/abs/2307.01426).

Evaluating Deepfake Detectors in the Wild already investigates practical detector failure and ordinary processing including compression and enhancement. This is especially relevant because this project uses Swappir. [Original paper](https://arxiv.org/abs/2507.21905).

GenD studies broad generalization and paired real/fake training; its published record also includes robustness evaluation. [Author manuscript](https://arxiv.org/abs/2508.06248).

DPL already reports cross-quality, cross-dataset evaluation with JPEG compression. Consequently, the joint evaluation of dataset shift and processing cannot itself be claimed as new. [ACCV 2024 paper](https://openaccess.thecvf.com/content/ACCV2024/papers/Zhang_DPL_Cross-quality_DeepFake_Detection_via_Dual_Progressive_Learning_ACCV_2024_paper.pdf).

A defensible candidate contribution is a reproducible, carefully bounded replication and extension: paired processing effects, class-specific failures, source-group uncertainty, and a controlled intervention on restored face-swap domains. Whether this is enough for a particular journal remains unresolved. A new title does not create methodological novelty.

**Scope contract**

Include still-image facial manipulation detection; binary real/fake labels as defined by each dataset; prepared facial crops; original and controlled degraded inputs; source-domain and external evaluation; false alarms, missed fakes and measured CPU cost.

Exclude audio, temporal/video-level accuracy claims, broad fully synthetic scene detection, adversarial-attack defenses, biometric identity verification and exact manipulated-pixel localization from the central study. The app can retain these separate engineering features where implemented. Image frames extracted from videos are not independent video-level evidence.

Here, 'real' means no labeled facial forgery. It need not mean an entirely unedited photograph: the Swappir real/fake subset includes GPEN processing in both classes. 'Original' means the dataset-provided baseline, not pristine camera media. Synthetic processing simulates specific operations, not an actual social platform's complete pipeline.

**Verified project foundation and limitations**

| Evidence | What it supports | Limitation |
| --- | --- | --- |
| ViT adapter: 99.40% source accuracy; 50% external Swappir accuracy, 0% fake recall | A substantial measured transfer failure | Deepfake-specific pretrained encoder; unknown pretraining overlap; inspected subset |
| ResNet18: 99.05% source accuracy; 50% external accuracy, 0% fake recall | Failure is not confined to the existing ViT configuration | Different initialization and training regime; one seed |
| Augmentation pilot: 98.375% versus 96.125% corrupted-development balanced accuracy; both 50% external accuracy | The tested mild augmentation did not improve this protocol | Small, fixed three-epoch pilot; not all augmentation methods |
| Balanced adaptation: 79.5% reserved Swappir accuracy | Improvement on represented domains under an exploratory partition | Inspected Swappir was repurposed; not a new untouched benchmark |
| Frozen balanced checkpoint: 49.5% Roop accuracy, 5% fake recall | Historical unseen-method failure | Same publisher/restoration family; Roop later entered multi-method training |
| Multi-method checkpoint: 45% balanced accuracy on 100 HiDF images | Additional failure on separately sourced evaluation | Small sample; limited generator/identity metadata; now inspected |

Records: ADAPTER_EXPERIMENT.md, RESNET_CONTROL.md, EXTERNAL_EVALUATION.md, MULTIMETHOD_TRAINING.md and the corresponding output/research reports. Historical documents contain superseded status paragraphs; final run reports and frozen protocols must identify each manuscript result.

Prepared OpenForensics crops use annotation boxes and face-region masks. This does not measure the live application's face-finding performance. The original audit found likely development/calibration near-duplicate families; later pilot protocols quarantined them. New main experiments must consistently use an audited manifest rather than mixing old and corrected partitions.

The historical probability-clipping issue can distort ranking after logit reconstruction. Current extraction supports raw logits and tokenized source overlap checks. Use and verify those paths for new results; do not label the old defects as necessarily still present. Preserve original reports and clearly identify corrected reanalyses.

**Proposed experiment design**

Models: ResNet18 and a general-purpose pretrained ViT with documented provenance, plus one established published detector baseline if feasible. The existing deepfake-pretrained ViT remains a useful legacy comparator. If only existing checkpoints are used, describe a comparison of detector configurations, not a causal CNN-versus-Transformer architecture experiment.

The current research models jointly optimize classification and coarse localization. Keep supervision consistent across main model comparisons, or add a classification-only ablation if the paper attributes findings to localization. Do not compare a jointly supervised custom model to an ordinary classifier and ascribe every difference to its backbone.

Data: an audited source train/development/calibration/test split; already inspected external subsets for exploratory analyses; at least one fresh independently sourced holdout after protocol freeze. Aim for two distinct external domains if claiming cross-domain consistency; this is a design recommendation, not a universal journal rule. Select sample size by the desired precision and the number of independent source/identity groups, not an arbitrary number of crops. Preserve official split restrictions.

An unseen method must be absent from all training/model-selection data. Unseen to downstream training is weaker than unseen to undocumented pretraining. Separately sourced data do not prove complete identity or source independence. Group connected donor/target identities and all original/derived images; document unknown identities and incomplete near-duplicate screening.

Candidate processing grid, to freeze using development data: baseline; JPEG quality 90/70/50/30; resize to 75%/50%/25% followed by restoration; Gaussian blur at explicitly specified radii; one predeclared combined resize-plus-JPEG condition. These are proposed levels, not completed results or mandatory standards. Specify codec, interpolation, crop order, resolution and blur units. Apply the same recipe to real and fake images, retain lineage, and never count derivatives as new independent examples.

Core matrix: model configuration × evaluation domain × processing condition. For the main detector-only experiment, fix crop coordinates before applying processing. If testing preprocessing end to end, run a separate experiment with face detection after processing and report failures and class-specific coverage.

Repeat training with three seeds as a practical starting point; five if affordable. This estimates training variability, not population diversity. Use comparable model-selection budgets rather than requiring an identical learning rate or epoch count for every architecture. Freeze weights, processing recipes, sample selection, thresholds, primary comparisons and stopping rules before fresh holdout evaluation.

**Measurements and analysis**

Use raw-logit AUROC as the primary ranking metric. Report balanced accuracy, fake recall and false-positive rate at a threshold selected by a predefined source-development/calibration rule and then frozen. Include AP with class prevalence, confusion matrices, scored coverage and failures. Accuracy alone can hide complete fake-detection failure on balanced sets.

For each domain compute the paired change between original and degraded samples. Compare these changes across domains as a descriptive interaction contrast; independently sampled domains and different manipulation/content distributions prevent a simple causal attribution to 'domain shift.' Report original scores as well as changes because near-chance baselines can obscure further degradation.

Bootstrap connected source/identity groups while keeping all conditions paired within each group. Give intervals for the main metric differences; report seed variability separately rather than treating predictions from multiple seeds as new independent samples. Predeclare primary comparisons and handle or clearly label multiple exploratory tests. Small or degenerate intervals from balanced paired data do not imply certainty about deployment.

Measure score-only and optional explanation/probe latency separately on documented hardware, with batch size, thread count, warm-up, repetitions and whether model loading is included. Do not claim real-time operation from an upload demo.

**Paper components and planned evidence**

| Component | Required content |
| --- | --- |
| Abstract | Problem, precise image scope, design, measured results and bounded conclusion; no invented results |
| Introduction | Practical motivation, gap relative to closest studies, questions and contributions |
| Related work | Detector comparison, domain transfer, cross-quality evaluation and reproducibility; a comparison matrix of actual differences |
| Data and methods | Dataset roles, eligibility, labels, crop preparation, leakage audit, model provenance, losses and thresholds |
| Experimental protocol | Processing grid, seeds, baselines, compute budget, freeze procedure and statistics |
| Results | Source/external table; degradation curves; class-specific failures; paired differences and intervals; augmentation ablation if included |
| Discussion | Supported explanations versus hypotheses; what practical claims the results justify |
| Limitations and ethics | Small subsets, unknown identities/pretraining, inspected tests, annotation/preprocessing differences, data permissions and privacy |
| Reproducibility | Code version, environment, manifests or permitted identifiers, hashes, seeds, configs and per-sample predictions where permitted |
| Conclusion | Answers to the questions without claiming universal reliability |
| Declarations | Data/code availability, funding, conflicts, author contributions and journal-specific AI-use disclosure where applicable |

Keep Grad-CAM illustrations supplementary unless quantitatively evaluated. They show model influence, not verified edited pixels or causal explanations. Keep application screenshots as system context; the interface is not evidence of detector accuracy or journal novelty.

**Decision before submission**

Proceed with this narrowed scope as a proposal. First compare the closest full papers and identify a contribution the target journal recognizes (replication/empirical evaluation or a methodological contribution). Then freeze an auditable protocol, finish the missing controlled experiments, and write claims from those results. Existing failures can form a valuable transparent empirical record, but neither novelty nor journal acceptance has been verified. No new training, data acquisition, deployment or benchmark execution was performed during this scope review.
