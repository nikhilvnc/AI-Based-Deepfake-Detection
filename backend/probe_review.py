"""Fixed-cost score probes plus an optional worst-shift attribution audit.

Heuristic review cues, never a calibrated confidence or authenticity decision.
"""
import math

from backend.stability import probe_images, positive_cosine
from backend.evidence import occlusion_evidence


def probe_review(image, score, predict_many, evidence=None, audit_map=False):
    variants = probe_images(image)
    scores = list(predict_many([view for _, view in variants]))
    if len(scores) != len(variants) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in [score, *scores]):
        raise ValueError('Invalid model scores in robustness probes')
    checks = [{'transformation': name, 'score': value, 'score_shift': value-score}
              for (name, _), value in zip(variants, scores)]
    worst = max(range(len(scores)), key=lambda i: abs(scores[i]-score))
    all_scores = [score, *scores]
    flips = sum((s >= .5) != (score >= .5) for s in scores)
    shift = abs(scores[worst]-score)
    # These are explicit diagnostic flags; .5/.15 are NOT validated verdict cutoffs.
    flags = []
    if flips:
        flags.append('The model changes sides of the diagnostic 0.5 threshold after routine image processing.')
    if shift >= .15:
        flags.append('At least one transformation changes the raw score by 15 or more points.')
    if .35 <= score <= .65:
        flags.append('The original classifier output is close to its decision boundary.')
    result = {'version': 'four-probe-worst-shift-v1', 'checks': checks,
              'minimum_score': min(all_scores), 'maximum_score': max(all_scores),
              'max_absolute_shift': shift, 'diagnostic_flips': flips,
              'review_priority': 'Elevated' if flags else 'Routine', 'flags': flags,
              'confidence_status': 'Uncalibrated', 'worst_transformation': variants[worst][0],
              'additional_score_views': 4, 'additional_attribution_views': 0,
              'note': 'This range describes processing sensitivity, not a confidence interval. Stable predictions can still be wrong.'}
    if audit_map and evidence and 'signed_score_drops' in evidence:
        metadata, _ = occlusion_evidence(variants[worst][1], predict_many)
        result['worst_map_alignment'] = positive_cosine(evidence, metadata)
        result['additional_attribution_views'] = 17
        result['map_note'] = 'Positive occlusion-map cosine on the largest score-shift probe; not a manipulation mask.'
    return result
