"""Fixed baseline boxes for matched original/face-swap frame pairs."""
import math
import numpy as np


def original_face_box(detections, width, height, threshold=.9, minimum_side=40, margin=.2):
    """Select exactly one qualifying original-frame face; never inspect fake scores."""
    if width < 1 or height < 1: raise ValueError('Invalid frame size')
    candidates = []
    for detection in [] if detections is None else detections:
        values = np.asarray(detection, dtype=float)
        if values.shape != (15,) or not np.isfinite(values).all():
            raise ValueError('Malformed YuNet output')
        x, y, w, h = values[:4]
        if values[-1] >= threshold and w >= minimum_side and h >= minimum_side:
            candidates.append((x, y, w, h, values[-1]))
    if len(candidates) != 1:
        return None, 'no_qualifying_original_face' if not candidates else 'multiple_original_faces'
    x, y, w, h, score = candidates[0]
    box = [max(0, math.floor(x - margin * w)), max(0, math.floor(y - margin * h)),
           min(width, math.ceil(x + (1 + margin) * w)), min(height, math.ceil(y + (1 + margin) * h))]
    if box[2] <= box[0] or box[3] <= box[1]: return None, 'invalid_clipped_box'
    return {'box': box, 'original_face_detection_score': float(score)}, None
