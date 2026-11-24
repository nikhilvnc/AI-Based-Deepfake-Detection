# AI-Based Facial Deepfake Detection under Dataset Shift and Image Degradation: A Controlled Empirical Study

Journal-neutral working draft, 4 November 2026. This draft reports the completed frozen experiment. Author metadata and declarations require author review; submission readiness is tracked separately in [JOURNAL_SUBMISSION_READINESS.md](JOURNAL_SUBMISSION_READINESS.md). It is not a claim of established novelty or journal acceptance.

## Abstract

Performance on familiar facial-forgery data may not describe detector behavior on separately sourced images or after ordinary image processing. We evaluated two computationally modest detector configurations: frozen ImageNet-initialized ResNet18 and ViT-B/16 encoders with classification-only linear heads. Each configuration used three head-fitting seeds and an identical source-development selection budget. Evaluation covered 1,106 previously inspected OpenForensics test crops from 512 known source groups and 640 independently sourced DeepfakeTIMIT/VidTIMIT frame records from 16 connected subject-pair groups. A prospective alignment rule retained 600 external crops and recorded 40 preparation failures. Twelve fixed-crop processing conditions covered JPEG compression, resizing and blur. We measured raw-logit AUROC, class-specific outcomes at frozen source-calibration thresholds, paired connected-group uncertainty and CPU latency. Baseline source AUROC was 0.9409 for ResNet18 and 0.9723 for ViT-B/16, falling to 0.4277 and 0.4491 externally. Both configurations classified every usable external baseline crop as real, producing 50% balanced accuracy and zero fake recall. All six primary source-domain degradation contrasts were negative with multiplicity-adjusted intervals below zero. Externally, ViT ranking improved under resizing and blur while fake recall remained zero at the frozen thresholds. These findings show that processing effects depend on the evaluated configuration and domain, and that improved ranking need not restore fixed-threshold detection. Conclusions are limited by the older external generator, 16 known subject-pair groups, incomplete identity/pretraining information and different preparation histories.

**Keywords:** facial deepfake detection; dataset shift; image degradation; frozen features; paired evaluation; CPU inference.

## 1. Introduction

Deepfake detection evaluation requires more than a high aggregate score on a familiar dataset. A detector can rank familiar examples well while assigning separately sourced fake images scores below its operating threshold. Image processing can change that ranking and the score distribution differently. Reporting both ranking and class-specific decisions is therefore necessary to characterize the measured behavior.

These concerns are established in the literature. DeepfakeBench motivates consistent preprocessing and evaluation protocols [1]. Pirogov and Artemev examine detector failures and sensitivity to ordinary image manipulations [2], while cross-quality learning is explicitly addressed by DPL [3]. GenD investigates adaptation and transfer across a broad collection of benchmarks [4]. Accordingly, the present study does not propose a new detector or claim that cross-dataset degradation evaluation is itself novel.

We conduct a bounded empirical evaluation of two frozen-feature configurations that can be fitted and evaluated on a CPU workstation. The study asks:

1. **RQ1:** How do these configurations compare on reused source evaluation data and independently sourced facial-manipulation data?
2. **RQ2:** How do JPEG compression, resizing and blur change performance on paired images within each domain, and how do these changes differ descriptively between domains?

The evidence comprises fixed-crop processing applied symmetrically to both classes, saved raw logits, source-selected frozen thresholds, group-resampled paired effects, separate head-seed variability, explicit coverage failures and measured CPU cost. The optional augmentation question in the project proposal is outside this completed experiment. Video-level detection, broad AI-generated scene detection and manipulation localization are also outside its scope.

## 2. Related work and study positioning

DeepfakeBench standardizes data handling and evaluation across detectors [1]. Its motivation makes consistent input preparation a methodological requirement rather than a novelty claim. Evaluating Deepfake Detectors in the Wild reports difficult transfer behavior and adverse effects of common image operations [2]. DPL develops a learned method for cross-quality detection [3], whereas GenD uses parameter-efficient adaptation and evaluates transfer across multiple datasets [4]. We do not reproduce these specialist detectors, compare our scores directly with their differently prepared benchmarks, or infer superiority over them.

Our study examines a narrower setting: two ImageNet-initialized frozen encoders, matched linear-head supervision and selection budgets, one reused source subset and one external generator family. Its emphasis is the relationship between paired ranking changes and class-specific outcomes under unchanged thresholds. Related studies already address robustness and generalization; this record should be assessed as a bounded empirical contribution. The targeted comparison is not a systematic literature review. A closely related ITT 2025 comparison remains subject to full-text assessment before a submission-level contribution claim [10].

## 3. Materials and methods

### 3.1 Design and data roles

The unit of prediction was a prepared still facial crop. The unit of resampling was a known connected source or subject-pair group. A transformed version of a crop was a repeated condition, and an additional head-fitting seed was a repeated model fit; neither increased the count of independent source groups. The source and final-evaluation protocols were frozen separately. The final freeze preceded classifier inference on the fresh external selection and bound input hashes, heads, thresholds, processing, code, environment, statistical choices and stopping rules. It was a local prospective freeze, not an externally registered preregistration.

Source data came from the project's prepared subset of OpenForensics [5]. The retained train, development, calibration and test roles were existing project assignments, not a claim to reproduce the publisher's full official benchmark split. Applying a previously reviewed duplicate-family quarantine removed nine crops and retained 9,942. Source identity fields were unavailable. Known source groups preserve related crops, but are not verified independent people.

**Table 1. Data roles.** The selected source evaluation is a subset of the full audited source test pool and must not be added to that pool when counting unique images.

| Role | Real | Fake | Total | Known groups |
| --- | ---: | ---: | ---: | ---: |
| Source training | 2,969 | 3,000 | 5,969 | 2,708 |
| Source development | 489 | 497 | 986 | 681 |
| Source calibration | 488 | 499 | 987 | 671 |
| Full audited source test pool | 1,000 | 1,000 | 2,000 | 944 |
| Selected reused source evaluation | 580 | 526 | 1,106 | 512 |
| External eligible frame records | 320 | 320 | 640 | 16 |
| External prepared crops | 300 | 300 | 600 | 16 |

To select source evaluation data, known test groups were ordered by SHA-256 of a fixed salt plus group ID; the first 512 groups were retained with all their member crops. No image was selected using its new final-evaluation score. Nevertheless, the source test had been inspected historically and is reported as reused evaluation, not fresh confirmation. Source training, development and calibration alone entered feature extraction, head fitting, learning-rate selection and threshold selection.

The external selection used the higher-quality DeepfakeTIMIT release [6] and matched VidTIMIT originals [7]. The archive audit found 320 higher-quality source utterances. We selected one center frame for each manipulated utterance and its original, using floor(n/2) in the decoded or numerically ordered frame sequence. All 32 subjects were retained, with known donor/target links forming 16 connected subject-pair groups across archive quality variants. The external set was unseen by this project's classifier evaluation before final freeze; this does not prove absence from encoder pretraining.

The directly downloadable external dataset replaced an access-dependent candidate before classifier inference. Selection reflected access, grouping metadata and CPU/storage feasibility. A development-based precision exercise informed the 512-group source budget but did not establish external precision. Sixteen external groups cannot support a promised five-percentage-point class-rate precision or a broad claim across modern generators. Real denotes absence of the dataset's labeled facial forgery, not certification of an unedited camera photograph.

### 3.2 Input preparation, grouping and screening

Source crops used existing annotation-based boxes and had already been thumbnailed to at most 320 pixels. No segmentation or localization target entered classifier training. External geometry was fixed using the original frame only. A pinned OpenCV YuNet detector used score threshold 0.9, NMS threshold 0.3, top-k 1,000 and a minimum box side of 40 pixels. Exactly one qualifying face was required. A margin of 20% of box width/height was added on each side; left/top coordinates were floored, right/bottom coordinates ceiled, and coordinates clipped to the frame. The identical box was applied to both original and manipulated members.

The prospective eligibility rule required equal original/fake frame counts and dimensions. Twenty utterance pairs failed the frame-count requirement. Both members of each failed pair were preserved as explicit preparation failures, without fallback frames or manual replacement. The remaining 600 crops were independently reproduced pixel-for-pixel. All 16 external groups retained usable crops. This is an original-guided detector-only experiment; the availability of a paired original does not reflect arbitrary user uploads.

Before inference, a predeclared perceptual screen compared all 9,942 source crops with 600 external crops. It used a 32-square grayscale Lanczos image, DCT-derived 64-bit hash and a Hamming-distance threshold of four. No candidates were found in 5,965,200 comparisons; the minimum distance was six. This heuristic screen supplements the earlier source quarantine but has unmeasured sensitivity. Hashes and recorded group identifiers do not resolve unknown cross-dataset identities or pretraining overlap.

### 3.3 Detector configurations and fitting

We used torchvision ImageNet-1K V1 initializations for ResNet18 [8] and ViT-B/16 [9]. Encoder parameters were frozen and the encoders remained in evaluation mode. ImageNet output classifiers were removed to extract 512-dimensional pooled ResNet features and 768-dimensional final ViT class-token features. Each configuration used a single linear binary head with bias. No localization loss, learned fusion, metric-learning objective or probability-calibration model was used.

Both encoders received the same RGB 224 × 224 canvas and channel normalization with means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225), after pixel scaling to [0,1]. This common geometry intentionally differs from reproducing each published encoder's complete default center-crop inference pipeline.

For each encoder, baseline features were cached once for 7,942 training/development/calibration crops. Heads used seeds 17, 42 and 73, learning-rate candidates 0.001 and 0.003, AdamW with weight decay 0.01, batches of 64, and 30 epochs without augmentation. For N training examples and class count n_c, each example of class c received weight N/(2n_c) in binary cross-entropy with logits. These weights have mean one over the training split. Seeded shuffling and initialization were repeated for every candidate; the final epoch was used.

The learning rate maximizing mean baseline development AUROC across the three seeds was selected; a tie would select the smaller rate. Both configurations selected 0.003. Thus each encoder received six head-fitting candidates under matched supervision and selection budgets. The seeds quantify linear-head initialization and optimization variation, not repeated encoder pretraining. This comparison cannot isolate a causal effect of CNN versus Transformer architecture.

### 3.4 Thresholds and processing conditions

A separate threshold was selected for each chosen head using baseline source-calibration data only. Candidates comprised observed logits and a value just above the maximum. Selection maximized balanced accuracy, breaking ties by lower false-positive rate, distance to zero logit and then higher threshold. A score greater than or equal to that threshold predicted fake. Thresholds were frozen across both domains and all conditions; they are not calibrated confidence probabilities.

The stored crop was bilinearly resized to a 224 × 224 RGB baseline canvas. Each condition began from that same canvas, except the explicitly ordered combined operation. The grid contained baseline; JPEG quality 90, 70, 50 and 30; resizing to 168, 112 and 56 square pixels followed by bilinear restoration to 224; Gaussian blur radii 0.5, 1 and 2 pixels; and resizing to 112, restoring to 224, then JPEG quality 50. Pillow JPEG encoding used 4:2:0 subsampling, optimize=False and progressive=False, followed by decoding. The environment recorded Pillow 11.2.1, JPEG codec version 8.0 and libjpeg-turbo availability. Blur used Pillow GaussianBlur radius, not an unspecified kernel or alternative sigma convention.

Both classes received identical recipes. Face detection was never repeated after degradation. These transformations simulate selected operations, not a complete social-media pipeline. Source JPEG history, external original JPEG frames and manipulated video encoding remain part of the baseline; converting prepared crops to PNG does not remove those histories.

### 3.5 Outcomes and statistical analysis

The primary ranking endpoint was AUROC calculated directly from saved fake-class logits, with half credit for ties. Average precision used raw-score threshold blocks and was accompanied by scored fake prevalence. Fixed-threshold outcomes were balanced accuracy, fake recall, real recall, false-positive rate (FPR) and TP/FP/TN/FN counts. Coverage was scored images divided by eligible images and was also reported by class. Preparation/decode/processing failures had null scores with explicit reasons; hash changes, nonfinite outputs or model errors stopped execution.

Absolute condition metrics used available scored cases. Primary paired effects used the common successful cohort across every condition and selected seed within a configuration/domain. For a condition c, the estimand was the mean across the three fitted heads of AUROC(c) − AUROC(baseline), not the AUROC of an averaged-score ensemble. The three primary conditions were JPEG 50, resize 50% and blur radius 1. Across two configurations and two domains these formed a prespecified family of 12 comparisons.

Known connected groups were sampled with replacement for 2,000 bootstrap draws using seed 20261103. Every draw carried all conditions and heads together. We report pointwise 95% percentile intervals and Bonferroni-adjusted percentile intervals using tail probabilities 0.025/12 and 1 − 0.025/12. These are approximate group-sampling intervals conditional on the fitted heads; they are not complete training or deployment uncertainty. Adjusted tails have limited Monte Carlo resolution at this draw count. Intervals were suppressed for fewer than two groups or fewer than 95% valid two-class resamples. Standard deviation across fitted seeds was reported separately.

Baseline AUROC and class-rate intervals were pointwise group-bootstrap estimates on the common cohort. External-minus-source degradation contrasts were exploratory: groups were resampled separately because no known group identifier crossed the two domains. Unknown identity overlap remains unresolved. Such contrasts are descriptive and cannot isolate dataset shift from differing content, forgery methods, encoding or crop preparation.

### 3.6 CPU measurement and reproducibility

Execution used an Intel Core i5-13500H, 16 logical cores, approximately 16.9 GB RAM, Windows 11, Python 3.12.14, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu and NumPy 2.2.5. CPU float32 inference used four intra-operation and one inter-operation threads. Controlled timing used source-development images, ten warm-up iterations and 100 timed repetitions at batch sizes one and 16. Score-only measurements began with loaded tensors; a separate mode decoded cached image bytes, resized, normalized and scored. Disk I/O, model loading and explanations were excluded from those timed regions. Model-loading measurements were retained separately.

Each timed configuration shared one encoder forward pass across its three heads. Based on development feasibility checks, final scoring batched ResNet's 12 conditions together and processed ViT conditions singly. All 432 logits in a six-image development regression check exactly reproduced the saved pilot values. The final worker enforced a cumulative two-hour inference cap across resumes and a 1 GB report/prediction cap. Statistical reporting followed inference. Source fitting and final inference used separate preserved freezes.

## 4. Results

### 4.1 Completion, coverage and baseline performance

All 3,492 model/image entries completed, yielding 125,712 score-or-failure records. There were 122,832 finite scores and 2,880 preparation-failure records: the 40 failed external inputs expanded over two configurations, 12 conditions and three heads. No additional scoring failures occurred. All 1,106 source crops and 600 prepared external crops were scored under every condition and seed, so available-case and common-cohort samples coincided within each domain.

**Table 2. Baseline metrics, averaged across three fitted heads.** AUROC intervals are pointwise 95% connected-group estimates. Rates are fractions. Source scored fake prevalence is 0.4756; external scored prevalence is 0.5000. All per-seed confusion matrices and operating points are in the accompanying metric tables.

<!-- BEGIN VERIFIED BASELINE -->
| Configuration | Domain | AUROC [pointwise interval] | Balanced accuracy | Fake recall | FPR | AP | Coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | Reused source | 0.9409 [0.9279, 0.9531] | 0.8548 | 0.7934 | 0.0839 | 0.9377 | 1.0000 |
| ResNet18 | External | 0.4277 [0.3637, 0.4831] | 0.5000 | 0.0000 | 0.0000 | 0.4414 | 0.9375 |
| ViT-B/16 | Reused source | 0.9723 [0.9639, 0.9800] | 0.9066 | 0.8771 | 0.0638 | 0.9687 | 1.0000 |
| ViT-B/16 | External | 0.4491 [0.3954, 0.4984] | 0.5000 | 0.0000 | 0.0000 | 0.4407 | 0.9375 |
<!-- END VERIFIED BASELINE -->

ViT had the higher observed source AUROC and balanced accuracy. This descriptive configuration comparison does not establish an architectural advantage. Both external baseline configurations classified all 600 prepared crops as real for every seed: TP=0, FN=300, TN=300 and FP=0 per head. Their zero FPR therefore coexisted with complete failure to identify labeled external fakes. External baseline balanced accuracy was 0.5000, despite preparation coverage of 0.9375 per class.

Baseline AUROC seed standard deviations were 0.0012 and 0.0001 on source data for ResNet and ViT, respectively, and 0.0044 and 0.0087 externally. Small head-seed variation does not resolve between-group uncertainty. The observed all-real external decisions yielded degenerate bootstrap intervals for class rates and balanced accuracy; these are consequences of the observed resampling support, not proof of zero population uncertainty.

### 4.2 Paired degradation effects

All six primary source-domain AUROC changes were negative, with adjusted intervals below zero. JPEG 50 reduced mean AUROC by 0.0402 for ResNet and 0.0218 for ViT. At resize 50%, the reductions were 0.0473 and 0.0481; at blur radius 1 they were 0.0444 and 0.0417. Class-specific outcomes also changed: ViT source fake recall declined from 0.8771 at baseline to 0.3340 under resize 50% and 0.3688 under blur radius 1.

**Table 3. Primary paired AUROC changes.** Adjusted intervals use the full family of 12 comparisons. Negative values indicate lower AUROC than baseline. The resampling cohort contains 512 source groups or 16 external subject-pair groups; seed SD is separate.

<!-- BEGIN VERIFIED PRIMARY -->
| Configuration | Domain | Condition | Mean AUROC change | Family-adjusted interval | Seed SD |
| --- | --- | --- | ---: | --- | ---: |
| ResNet18 | Reused source | jpeg_50 | -0.0402 | [-0.0558, -0.0255] | 0.0007 |
| ResNet18 | Reused source | resize_50 | -0.0473 | [-0.0685, -0.0315] | 0.0002 |
| ResNet18 | Reused source | blur_10 | -0.0444 | [-0.0621, -0.0297] | 0.0001 |
| ResNet18 | External | jpeg_50 | 0.0354 | [-0.0200, 0.0884] | 0.0004 |
| ResNet18 | External | resize_50 | -0.0059 | [-0.0404, 0.0260] | 0.0024 |
| ResNet18 | External | blur_10 | -0.0086 | [-0.0354, 0.0206] | 0.0008 |
| ViT-B/16 | Reused source | jpeg_50 | -0.0218 | [-0.0348, -0.0105] | 0.0017 |
| ViT-B/16 | Reused source | resize_50 | -0.0481 | [-0.0663, -0.0320] | 0.0018 |
| ViT-B/16 | Reused source | blur_10 | -0.0417 | [-0.0587, -0.0278] | 0.0017 |
| ViT-B/16 | External | jpeg_50 | -0.0076 | [-0.0474, 0.0339] | 0.0030 |
| ViT-B/16 | External | resize_50 | 0.1301 | [0.0852, 0.1770] | 0.0055 |
| ViT-B/16 | External | blur_10 | 0.1099 | [0.0740, 0.1520] | 0.0026 |
<!-- END VERIFIED PRIMARY -->

ResNet's external primary intervals all included zero. ViT's external resize-50 and blur-1 changes were positive: 0.1301 and 0.1099, respectively, with adjusted intervals above zero. However, its fake recall stayed zero for both conditions at the frozen thresholds. Its corresponding AUROCs were 0.5792 and 0.5591, so the positive changes did not imply strong external discrimination. The external JPEG-50 interval included zero.

![Figure 1. AUROC severity curves](../output/research/journal-results-20261104/degradation-auroc.png)

**Figure 1.** Mean raw-logit AUROC over three fitted heads. Shading is the minimum-to-maximum seed range, not a confidence interval. Base denotes the dataset baseline after fixed crop preparation. The combined resize/JPEG condition appears in the supplementary numeric table rather than these single-operation panels.

![Figure 2. Primary paired effects](../output/research/journal-results-20261104/paired-auroc-effects.png)

**Figure 2.** Paired AUROC changes with family-adjusted group-bootstrap intervals, conditional on the three fitted heads. The source/external sign difference for ViT resizing and blur concerns ranking, not recovery of fake recall at the frozen operating point.

### 4.3 Exploratory cross-domain contrasts

The external-minus-source change for ViT was 0.1782 for resizing, with pointwise interval [0.1466, 0.2160], and 0.1517 for blur, with interval [0.1243, 0.1845]. The analogous JPEG contrast was 0.0142, with interval [−0.0168, 0.0441]. These contrasts quantify differing responses in the evaluated datasets; their intervals are exploratory and not part of the primary multiplicity-adjusted family. They do not distinguish a content effect from a manipulation, compression-history or crop-preparation effect. Complete contrasts for both configurations are supplied in the accompanying results package.

### 4.4 CPU cost and verification

**Table 4. Controlled CPU timing.** Values are seconds per batch, reported as median / p95. Each configuration shares its encoder across all three heads. Decode/score includes cached-byte decoding and normalization but no disk I/O, model loading or explanation computation.

| Configuration | Batch | Score-only median / p95 | Decode/score median / p95 |
| --- | ---: | ---: | ---: |
| ResNet18 | 1 | 0.0448 / 0.0483 | 0.0523 / 0.0566 |
| ResNet18 | 16 | 0.4540 / 0.4874 | 0.5474 / 0.5725 |
| ViT-B/16 | 1 | 0.2669 / 0.2774 | 0.2737 / 0.2850 |
| ViT-B/16 | 16 | 3.5120 / 7.9999 | 7.9476 / 8.3482 |

Larger ViT batches were variable, and batch throughput should not be extrapolated from the batch-one median. The complete final worker took 103.66 minutes including reporting, with inference reaching completion at 103.12 minutes. This total matrix runtime is distinct from the controlled latency experiment and does not establish real-time upload performance.

All final prediction files passed provenance and grid checks. An independent pairwise-concordance implementation reproduced 144 absolute metric tables, and a separate weighted-histogram calculation reproduced all 12 primary paired intervals within absolute tolerance 1e-10. Five additional verifier tests passed. Baseline and cross-domain interval implementations had synthetic tests but were not independently recomputed in that artifact audit. Verification establishes record and calculation consistency, not representativeness of the sampled datasets.

## 5. Discussion

### 5.1 Transfer failure despite strong source ranking

RQ1 reveals a clear boundary in the evaluated configurations: high reused-source ranking did not transfer to the independently sourced external crops. The external all-real decision pattern makes the failure practically consequential at the source-selected operating points. Neither high source AUROC nor low external false-positive rate is sufficient evidence of a useful external detector.

Changing the threshold after inspecting this holdout could alter class rates, but would answer a different, adapted-domain question. It would not repair the evidence for the frozen evaluation. Likewise, reversing the direction of below-chance scores after inspection would be an outcome-dependent modification. Neither intervention was performed. The external set is now inspected and cannot serve again as an untouched final holdout following such tuning.

### 5.2 Processing sensitivity involves ranking and score location

RQ2 shows that the same processing operation need not move ranking metrics in the same direction in different domains. Resizing and blur reduced ViT source AUROC yet increased it externally. At the same time, the source-selected thresholds detected no external fakes in those conditions. AUROC depends on ordering, whereas recall at a fixed threshold also depends on where scores lie relative to that threshold. The observed discrepancy therefore warrants reporting both outcomes.

The mechanisms remain uncertain. Processing might suppress content, encoding or manipulation cues differently, but this experiment does not identify which cues the models use or whether they are causally related to forgery. The shared crop geometry and within-image transformations control the imposed operation; they do not equate the source and external domains. Grad-CAM illustrations would not establish a causal mechanism or a verified manipulation mask and are not used to support these interpretations.

### 5.3 Practical and methodological implications

For these configurations, a deployment claim would require evidence beyond the tested source subset. The present study supports preserving source-only operating points during transfer evaluation, reporting missed fakes alongside false alarms, and retaining explicit preparation failures. It also illustrates why apparently favorable processing changes need a baseline context: improving from a poor AUROC and leaving all decisions unchanged is not a demonstrated practical detection improvement.

The lightweight fitting setup makes the experiment feasible on a CPU, but its efficiency is achieved partly by freezing encoders and restricting the comparison to linear heads. It does not measure the potential of full fine-tuning or specialist forensic models. Evaluation and interface functionality are separate: the existing application is an engineering demonstration, and these results did not automatically replace its deployed models.

## 6. Limitations, data use and reproducibility

The external evaluation covers an older controlled generator and only 16 known subject-pair groups. It cannot establish modern in-the-wild, multi-generator or video-level generalization. The source test was historically inspected, source identity metadata were absent, and the perceptual screen was incomplete. The absence of known shared group IDs does not prove identity independence. ImageNet pretraining overlap is unresolved.

Preparation differs between domains: source annotation crops had a thumbnail history, while external crops used paired-original-guided detection. Original JPEG frames and encoded manipulated videos can carry distinct histories. Such differences remain possible confounders even when subsequent transformations are symmetric. Matching frame counts and dimensions does not independently prove perfect temporal or pixel correspondence. Excluding misaligned utterance pairs from scoring may also change the evaluated subset; reporting their class-specific coverage does not prove that missingness is random.

Bootstrap intervals describe sampling over observed groups conditional on fitted heads. They do not include unknown grouping errors, alternate pretraining runs or deployment distribution changes. Adjusted extreme quantiles have limited resolution with 2,000 draws. Degenerate intervals for constant external decisions should not be interpreted as precise population guarantees. This study neither estimates calibrated confidence nor tests an abstention policy.

Source preparation, selection, weights, heads, thresholds, processing and predictions have local hash-bound artifacts. The final freeze's canonical SHA-256 is `f32dd75599005682d624ffaaba870b70011a5d49f42cd2417ed53e2efbb53ef5`. The manuscript evidence ledger maps reported tables to those files. Public code/data availability requires a separately prepared, permitted release; the existence of local files is not a public availability statement. Dataset attribution requirements and access notices must accompany any authorized release. No transformed face media are included in the manuscript figures.

Author-specific funding, conflicts, contributions, institutional ethics requirements and the target journal's AI-assistance disclosure remain to be completed by the authors. No ethics exemption, approval or participant-consent statement is inferred from public download availability.

## 7. Conclusion

Under the fixed evaluation protocol, the two frozen-feature configurations ranked reused source crops well but failed to detect external baseline fakes at their source-selected thresholds. JPEG compression, resizing and blur reduced source AUROC in all primary comparisons. External responses were configuration-dependent: ViT ranking improved under resizing and blur without recovering fake recall. The study therefore supports reporting paired ranking effects together with unchanged-threshold class outcomes, preparation coverage and known-group uncertainty. These findings are bounded to the evaluated data and configurations and do not establish a new detector or universal robustness.

## References

1. Yan, Z., Zhang, Y., Yuan, X., Lyu, S., and Wu, B. *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection*. 2023. [Author manuscript](https://arxiv.org/abs/2307.01426).
2. Pirogov, V., and Artemev, M. *Evaluating Deepfake Detectors in the Wild*. ICML 2025 DataWorld Workshop. [Author manuscript](https://arxiv.org/abs/2507.21905).
3. Zhang, D., Li, Y., Zhou, J., and Li, Y. *DPL: Cross-quality DeepFake Detection via Dual Progressive Learning*. ACCV 2024. [Author manuscript](https://arxiv.org/abs/2410.07633).
4. Yermakov, A., Cech, J., Matas, J., and Fritz, M. *Deepfake Detection that Generalizes Across Benchmarks*. Author manuscript, version 4, 2026. [Author manuscript](https://arxiv.org/abs/2508.06248v4).
5. Le, T.-N., Nguyen, H. H., Yamagishi, J., and Echizen, I. *OpenForensics: Large-Scale Challenging Dataset for Multi-Face Forgery Detection and Segmentation In-the-Wild*. ICCV 2021, pp. 10117–10127. [Publisher-hosted paper](https://openaccess.thecvf.com/content/ICCV2021/html/Le_OpenForensics_Large-Scale_Challenging_Dataset_for_Multi-Face_Forgery_Detection_and_Segmentation_ICCV_2021_paper.html).
6. Korshunov, P., and Marcel, S. *DeepFakes: a New Threat to Face Recognition? Assessment and Detection*. 2018. [Author manuscript](https://arxiv.org/abs/1812.08685); [DeepfakeTIMIT release](https://zenodo.org/records/4068245).
7. Sanderson, C., and Lovell, B. C. *Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference*. LNCS 5558, pp. 199–208, 2009. [Dataset author page and required citation](https://conradsanderson.id.au/vidtimit/).
8. He, K., Zhang, X., Ren, S., and Sun, J. *Deep Residual Learning for Image Recognition*. 2015 author manuscript. [Author manuscript](https://arxiv.org/abs/1512.03385).
9. Dosovitskiy, A., et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. 2021 revised author manuscript. [Author manuscript](https://arxiv.org/abs/2010.11929).
10. Abuzaghleh, O., Arram, A., and Kobbaey, T. *A Comparative Study of Deepfake Image Detection Models Across Public Datasets: Performance, Robustness, and Generalization*. ITT 2025, pp. 288–292, DOI 10.1109/ITT69610.2025.11352938. [Publisher record](https://ieeexplore.ieee.org/abstract/document/11352938). Full-text comparison remains pending; this entry does not substitute for that review.

## Appendix A. Frozen head operating points

**Table A1.** Fake is predicted when the saved raw logit is greater than or equal to the threshold. Full-precision values and checkpoint hashes remain in the final freeze; these displayed values are rounded.

<!-- BEGIN VERIFIED THRESHOLDS -->
| Configuration | Head seed | Threshold logit |
| --- | ---: | ---: |
| ResNet18 | 17 | 0.203254625 |
| ResNet18 | 42 | 1.616396308 |
| ResNet18 | 73 | 1.387807965 |
| ViT-B/16 | 17 | 0.681814551 |
| ViT-B/16 | 42 | 1.199152589 |
| ViT-B/16 | 73 | 1.334513664 |
<!-- END VERIFIED THRESHOLDS -->

## Appendix B. Local evidence package

- [Full numeric results, per-seed CSV and figures](../output/research/journal-results-20261104/results.md).
- [Independent artifact verification](../output/research/journal-final-verification-20261104/verification.json).
- [Final metrics](../output/research/journal-final-v1-20261104/metrics.json) and [frozen protocol](../output/research/journal-final-v1-20261104/final-freeze.json).
- [Manuscript evidence ledger](../output/research/journal-manuscript-revision-20261104/evidence-ledger.json).

These links identify local reproducibility artifacts, not a public repository or data-availability commitment.
