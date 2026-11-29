"""Render the executed engineering experiment without upgrading its claims."""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_three_class import OUT


def main():
    r=json.loads((OUT/'results.json').read_text())
    audit=json.loads((OUT/'audit.json').read_text())
    freeze=json.loads((OUT/'evaluation-freeze.json').read_text())
    lines=['# Three-class image detection: engineering experiment',
           '', 'This is a separate application experiment, not an extension or replacement of the frozen journal results.',
           '', '## Outcome', '',r['promotion_reason'],
           'No candidate was activated. The original image/video analysis and UI remain unchanged.',
           '', '## Data and verification', '',
           f"Acquired {audit['acquired']} images, retained {audit['retained']} after duplicate screening. Quarantined {len(audit['quarantined_groups'])} connected groups.",
           'The requested Google Images searches were performed, but top-ranked thumbnails were not used as ground truth. The acquisition uses documented dataset members instead. This is not a 300-image top-Google-results collection or an unseen Google Images benchmark.',
           'New acquisition: 100 real images, 100 paired facial deepfakes, and 100 generated portraits for train/development; an additional 30 real, 30 deepfake and 30 different-generator images were reserved for testing. Also integrated 200 existing OpenForensics training crops. These are pre-audit counts.',
           'Labels are verified against publisher provenance and archive membership, not independently proven forensic authenticity. Real means no publisher-labeled face swap; ordinary edits may exist.',
           'HiDF source/donor IDs were excluded from the earlier inspected subset and kept disjoint across partitions. Syn-Vis uses one image per base ID. OpenForensics retains its audited training split. Unknown cross-dataset identities and pretraining overlap remain unresolved.',
           'Duplicate checks: source-byte SHA256, decoded-pixel SHA256, and 64-bit difference-hash distance <=4 across splits; conflicts quarantine entire groups. This is not exhaustive semantic duplicate screening.',
           'Processing for every class: EXIF orientation, RGB, bilinear resize to 224×224, PNG. Both systems were compared on these prepared inputs, not full-resolution uploads.',
           '', '| Split/class | Retained images |','|---|---:|']
    for name,count in sorted(r['counts'].items()): lines.append(f'| {name} | {count} |')
    failures=sum('error' in p['baseline'] for p in r['predictions'])
    lines+=['',f'Baseline scoring errors: {failures}. Candidate prediction records: {len(r["predictions"])}. Errors are retained as unclassified; they are not dropped from accuracy denominators.']
    lines+=['','## Before/after metrics','','Macro precision/recall/F1 average the three classes. Baseline abstentions and ambiguous fake-type results count as unclassified and incorrect in all-sample accuracy; coverage is reported explicitly.',
            'The forced-channel comparator picks a class from the original binary scores; it is descriptive and is not the deployed application policy.',
            '', '| Split | System | Accuracy | Precision | Recall | F1 | Coverage |','|---|---|---:|---:|---:|---:|---:|']
    for split,systems in r['summaries'].items():
        for system,m in systems.items():
            values=' | '.join(f"{m[k]:.2%}" for k in ('accuracy','macro_precision','macro_recall','macro_f1','coverage'))
            lines.append(f'| {split} | {system} | {values} |')
    lines+=['','### Candidate test results by class','','| Class | Precision | Recall | F1 | Support |','|---|---:|---:|---:|---:|']
    for name,m in r['summaries']['test']['after_candidate']['per_class'].items():
        lines.append(f"| {name} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | {m['support']} |")
    lines+=['','## Training and reproducibility','',
            f"Frozen existing SigLIP encoder, newly trained three-class linear head. Selected epoch: {freeze['selected_epoch']} of 100. Weighted cross entropy, AdamW, learning rate 0.01, weight decay 0.001, seed 42. Feature normalization uses training statistics only; development macro F1 selects the checkpoint, with development loss as tie-breaker.",
            'Model selection preceded test inference. Raw candidate logits, probabilities, baseline decisions and confusion matrices are retained in results.json. Softmax confidence is not calibrated. This is classifier-head retraining, not full-backbone fine-tuning.',
            'Files: protocol.json, implementation-freeze.json, manifest.json, audit.json, training-history.json, evaluation-freeze.json, candidate.pt, baseline-cache.json and results.json in this directory.',
            '', '## Sources and terms','',
            '- HiDF: https://zenodo.org/records/16140829 — Kang, Jeong and Lee; CC-BY-NC-4.0; noncommercial research.',
            '- Syn-Vis-v0: https://huggingface.co/datasets/retowyss/Syn-Vis-v0 — Reto Wyss; individual images CC0; dataset compilation/documentation CC-BY-SA-4.0. Pinned revision in protocol.json. Derived curation retains the attribution/share-alike terms applicable to that source.',
            '- StyleGAN3: https://zenodo.org/records/18177207 — Mohammad Hafezi; author README explicitly specifies academic research/benchmarking use; no standardized license listed. No commercial deployment permission inferred.',
            '- OpenForensics: https://zenodo.org/records/5528418 — Le et al., ICCV 2021; CC-BY-4.0, existing audited training subset.',
            '', '## Limits and remaining work','',
            'The reserved real/deepfake samples share the HiDF publisher with training; only the synthetic generator changes in this test. The result does not establish cross-dataset real/deepfake generalization. The small sample, source/style confounds, and unknown pretraining overlap prevent a broad accuracy claim.',
            'A separate, verifiably labeled web-image benchmark and an independent real/deepfake dataset are still needed before replacing the app model. Do not tune on this inspected test and call it unseen again.',
            'The dataset has pronounced portrait and gender/style biases and does not establish performance on arbitrary scenes, animals, text graphics or video.',
            'Google search ranking is neither a class label nor permission to reuse an image; no unverified search results were relabeled to fill a quota.',
            'The historical journal artifacts and checkpoints were preserved.', '']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(OUT/'report.md')


if __name__=='__main__': main()
