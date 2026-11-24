# Initial literature and dataset audit

Checked 30 October 2026. This is a starting comparison, not a systematic review or verified novelty claim. The two unnamed 2026 preprints in the pasted proposal are not sufficiently identified to cite reliably and should not be invented.

| Primary source | Established topic | Consequence for VeriTrace |
| --- | --- | --- |
| [GenD: Deepfake Detection that Generalizes Across Benchmarks, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Yermakov_Deepfake_Detection_that_Generalizes_Across_Benchmarks_WACV_2026_paper.pdf) | Generalization across benchmarks and paired real/fake source training | A pretrained encoder adaptation alone is not a novelty claim; the current adapter is not a reproduction. |
| [Towards reliable deepfake detection from uncertainty calibration perspective](https://link.springer.com/article/10.1007/s44267-025-00100-2) | Packed ensembles and uncertainty calibration | Confidence calibration already has direct deepfake prior work. |
| [Divide and Conquer: Reliable Multi-View Evidential Learning for Deepfake Detection](https://proceedings.mlr.press/v306/kang26o.html) | Multi-view detection and uncertainty estimation | Combining views and uncertainty is insufficient as the proposed contribution. |
| [DeepfakeBench, official repository](https://github.com/SCLBD/DeepfakeBench) | Common detection/preprocessing benchmark | Use it as an external baseline reference; no benchmark reproduction is claimed here. |
| [FaceForensics++, official repository](https://github.com/ondyari/FaceForensics) | Facial manipulation dataset and research access | Obtain authorized media/masks, preserve official protocols and aligned coordinates. |
| [Celeb-DF, official repository](https://github.com/yuezunli/celeb-deepfakeforensics) | External facial deepfake dataset | Reserve for locked external evaluation rather than selecting thresholds on it. |

Our hypothesis, not a finding: localization-map stability under fixed degradations predicts errors beyond confidence, quality and score disagreement. The implemented ablations expose this comparison at matched coverage. A positive effect must survive external datasets, multiple seeds and paired source-level uncertainty analysis before a publication claim. Stable incorrect evidence and diffuse high-valued maps are possible; cosine alignment alone cannot establish useful localization.
