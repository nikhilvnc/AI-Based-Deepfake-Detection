"""Experimental score/map response to fixed input transformations."""
import io

import numpy as np
from PIL import Image, ImageFilter

from backend.evidence import occlusion_evidence


def positive_cosine(first, second):
    a = np.maximum(np.asarray(first['signed_score_drops'], dtype=float).ravel(),0)
    b = np.maximum(np.asarray(second['signed_score_drops'], dtype=float).ravel(),0)
    if a.max() < .005 or b.max() < .005:
        return None
    return float(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),0,1))


def probe_images(crop):
    """Geometry-preserving probes shared by training and evaluation."""
    variants = []
    for quality in (75, 50):
        buf = io.BytesIO()
        crop.save(buf, 'JPEG', quality=quality)
        with Image.open(io.BytesIO(buf.getvalue())) as decoded:
            variants.append((f'JPEG quality {quality}', decoded.convert('RGB')))
    resized = crop.resize((max(1,crop.width//2),max(1,crop.height//2)),Image.Resampling.BILINEAR).resize(crop.size,Image.Resampling.BILINEAR)
    return variants + [('50% downscale and restore', resized), ('Gaussian blur radius 0.7', crop.filter(ImageFilter.GaussianBlur(.7)))]


def concentration(values):
    positive = np.maximum(np.asarray(values, dtype=float).ravel(), 0)
    if positive.max() < .005:
        return None
    weights = positive / positive.sum()
    return float(np.sum(weights ** 2))


def check_stability(crop, score, evidence, predict_many):
    checks = []
    for name, image in probe_images(crop):
        metadata, _ = occlusion_evidence(image,predict_many)
        checks.append({'transformation':name, 'score':metadata['score'], 'score_shift':metadata['score']-score,
                       'positive_map_cosine': positive_cosine(evidence,metadata) if 'signed_score_drops' in evidence else None})
    scores = [score]+[check['score'] for check in checks]
    alignments = [c['positive_map_cosine'] for c in checks if c['positive_map_cosine'] is not None]
    return {'original_score':score, 'checks':checks, 'score_range':max(scores)-min(scores),
            'probe_version': 'jpeg75-jpeg50-resize50-blur07-v1',
            'prediction_std': float(np.std(scores)), 'mean_score': float(np.mean(scores)),
            'mean_map_alignment': float(np.mean(alignments)) if alignments else None,
            'evidence_concentration': concentration(evidence['signed_score_drops']) if 'signed_score_drops' in evidence else None,
            'evidence_type': 'model attribution, not manipulation localization',
            'max_absolute_shift':max(abs(check['score_shift']) for check in checks),
            'scope':'Fixed face crop; detector boxes are not recomputed after transformations.',
            'note':'Experimental sensitivity measurements, not confidence or authenticity. Stable predictions can be wrong. Map similarity is unavailable when positive attribution is negligible.'}
