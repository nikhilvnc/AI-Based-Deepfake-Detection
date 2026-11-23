"""Coarse fake-class occlusion attribution, not forgery localization."""
import io

import cv2
import numpy as np
from PIL import Image

GRID = 4
SIZE = 224


def jpeg(image):
    output = io.BytesIO()
    image.save(output, "JPEG", quality=92)
    return output.getvalue()


def gradcam_evidence(crop, detector, preserve_aspect=False):
    heat = detector.gradcam(crop)
    original = crop.convert('RGB')
    if preserve_aspect:
        original.thumbnail((1200,1200))
    else:
        original = original.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    weights = np.asarray(Image.fromarray(heat.astype(np.float32)).resize(original.size, Image.Resampling.BILINEAR))
    visible = bool(heat.max() > 0)
    if visible:
        # JET maps low attribution to blue and high attribution to red.
        # A constant blend keeps the full spatial colour scale visible.
        levels = (np.clip(weights, 0, 1) * 255).round().astype(np.uint8)
        colours = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = (np.asarray(original, dtype=np.float32) * .5 + colours * .5).round().clip(0,255).astype(np.uint8)
        rendered = Image.fromarray(overlay)
    else:
        rendered = original
    return {'method':getattr(detector,'gradcam_method','vit_gradcam'), 'target':getattr(detector,'gradcam_target','fake-class logit'),
            'layer':getattr(detector,'gradcam_layer','final encoder block layernorm_before'), 'grid_size':int(heat.shape[0]),
            'has_visible_support':visible, 'colormap':'JET', 'overlay_opacity':.5,
            'interpolation':'bilinear',
            'explanation':'Blue indicates lower relative attribution, green/yellow intermediate attribution, and red higher attribution to the fake-class output. Colours are scaled within each image.'}, jpeg(rendered)


def occlusion_evidence(crop, predict_many):
    # Matches the checkpoint's bilinear 224-square resize. Constant RGB crop-mean
    # replacement is applied before the repository's normalization/rescaling.
    original = crop.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    pixels = np.array(original)
    fill = tuple(int(v) for v in pixels.mean(axis=(0, 1)).round())
    baseline = predict_many([original])[0]
    patches = []
    for row in range(GRID):
        for col in range(GRID):
            modified = original.copy()
            modified.paste(fill, (col*56, row*56, (col+1)*56, (row+1)*56))
            patches.append(modified)
    scores = []
    for start in range(0, len(patches), 4):
        scores.extend(predict_many(patches[start:start+4]))
    deltas = baseline - np.asarray(scores, dtype=np.float64).reshape(GRID, GRID)
    positive = np.maximum(deltas, 0)
    maximum = float(positive.max())
    # Do not amplify numerical noise into a bright overlay.
    visible = maximum >= 0.005  # Display floor, not a validated authenticity threshold.
    strength = positive / maximum if visible else np.zeros_like(positive)
    weights = np.array(Image.fromarray(strength.astype(np.float32)).resize((SIZE, SIZE), Image.Resampling.NEAREST))
    alpha = weights[..., None] * 0.65
    overlay = (pixels * (1-alpha) + np.array([247, 154, 58]) * alpha).clip(0, 255).astype(np.uint8)
    top = np.unravel_index(int(positive.argmax()), positive.shape)
    metadata = {
        "method": "fake_class_occlusion", "grid_size": GRID, "input_size": SIZE,
        "baseline": "Per-channel mean RGB of resized face crop", "baseline_rgb": list(fill),
        "score": baseline, "signed_score_drops": deltas.round(7).tolist(),
        "max_positive_drop": round(maximum, 7), "display_floor": 0.005,
        "has_visible_support": visible,
        "strongest_region": {"row": int(top[0])+1, "column": int(top[1])+1} if visible else None,
        "explanation": (
            f"Masking grid row {top[0]+1}, column {top[1]+1} lowered the fake-class score by {maximum*100:.2f} points."
            if visible else "No region lowered the fake-class score by at least 0.5 points when masked; no positive support is highlighted."
        ),
        "limitations": "Relative positive attribution only. Masking changes the input distribution; this is not a manipulation mask, confidence estimate, or proof of authenticity.",
    }
    return metadata, {"original": jpeg(original), "overlay": jpeg(Image.fromarray(overlay))}
