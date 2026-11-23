import io
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InvalidMedia(ValueError):
    pass


def decode_image(content):
    if not content:
        raise InvalidMedia("The uploaded file is empty.")
    if len(content) > MAX_BYTES:
        raise InvalidMedia("Image exceeds the 10 MB limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InvalidMedia("Upload a JPEG, PNG, or WebP image, or use the video tab for MP4.")
                if getattr(source, "n_frames", 1) != 1:
                    raise InvalidMedia("Animated images are not supported. Upload a still image.")
                if source.width * source.height > MAX_PIXELS:
                    raise InvalidMedia("Image exceeds the 20 megapixel limit.")
                source.load()
                oriented = ImageOps.exif_transpose(source)
                if oriented.mode in {'RGBA','LA'} or 'transparency' in oriented.info:
                    rgba = oriented.convert('RGBA')
                    image = Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
                else:
                    image = oriented.convert('RGB')
                if min(image.size) < 64:
                    raise InvalidMedia("Image must be at least 64 pixels in both dimensions.")
                return image
    except InvalidMedia:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidMedia("File could not be decoded as a supported image, or is too large.") from exc


def find_faces(image):
    # Bounded detection resolution; all returned boxes use original-image coordinates.
    ratio = min(1.0, 1280 / max(image.size))
    resized = image.resize((round(image.width * ratio), round(image.height * ratio)))
    gray = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    faces = []
    for x, y, w, h in boxes:
        x, y, w, h = [round(int(v) / ratio) for v in (x, y, w, h)]
        # Margin is an explicit baseline choice, to be held fixed during evaluation.
        margin = round(max(w, h) * 0.15)
        bounds = (max(0, x-margin), max(0, y-margin), min(image.width, x+w+margin), min(image.height, y+h+margin))
        crop = image.crop(bounds)
        blur = float(cv2.Laplacian(cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        faces.append({"box": [x, y, w, h], "crop": crop, "blur_measure": round(blur, 2), "small_face": min(w, h) < 96})
    return sorted(faces, key=lambda f: f["box"][2] * f["box"][3], reverse=True)


def quality_indicators(crop, box):
    gray = cv2.cvtColor(np.array(crop.resize((224, 224), Image.Resampling.BILINEAR)), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    dark = float((gray < 20).mean())
    bright = float((gray > 235).mean())
    warnings_found = []
    if min(box[2:]) < 96:
        warnings_found.append("Small face: limited original facial detail.")
    if sharpness < 50:
        warnings_found.append("Low edge detail: blur or smooth content may hide forensic cues.")
    if brightness < 45 or dark > 0.5:
        warnings_found.append("Dark crop: some facial detail may be obscured.")
    if brightness > 210 or bright > 0.5:
        warnings_found.append("Bright crop: some facial detail may be washed out.")
    return {"face_width": box[2], "face_height": box[3], "sharpness_224": round(sharpness, 2),
            "mean_brightness": round(brightness, 2), "dark_fraction": round(dark, 4), "bright_fraction": round(bright, 4),
            "warnings": warnings_found,
            "summary": "Review input quality" if warnings_found else "No heuristic quality flags",
            "note": "Heuristic checks at 224 × 224; not validated confidence, visibility, or authenticity estimates."}
