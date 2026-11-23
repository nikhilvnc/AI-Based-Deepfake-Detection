"""Bounded local MP4 decoding via the FFmpeg backend shipped with OpenCV."""
import math

import cv2
import numpy as np
from PIL import Image

from backend.media import InvalidMedia

MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 30
MAX_FRAMES = 3600
SAMPLE_COUNT = 16


def sample_indices(frame_count):
    if frame_count < 1:
        raise InvalidMedia("Video contains no frames.")
    return np.linspace(0, frame_count-1, min(SAMPLE_COUNT, frame_count), dtype=int).tolist()


def capture(path):
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)


def metadata(cap):
    if not cap.isOpened():
        raise InvalidMedia("MP4 could not be opened. Try exporting the clip as H.264 MP4.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not all(math.isfinite(v) and v > 0 for v in (fps, count, width, height)):
        raise InvalidMedia("Video has missing or invalid timing/dimension metadata.")
    if fps > 120 or count > MAX_FRAMES:
        raise InvalidMedia("Video exceeds the 120 FPS / 3600 frame processing limit.")
    if count/fps > MAX_SECONDS + 0.001:
        raise InvalidMedia("Video exceeds the 30 second limit. Trim it before uploading.")
    if width*height > 1920*1080 or max(width, height) > 1920:
        raise InvalidMedia("Video exceeds Full HD. Resize to 1920 × 1080 or 1080 × 1920 or smaller.")
    if min(width, height) < 64:
        raise InvalidMedia("Video dimensions must be at least 64 pixels.")
    return {"fps": fps, "total_frames": int(count), "width": int(width), "height": int(height),
            "duration_seconds": round(count/fps, 4), "sampling": "Evenly spaced frame indices including first and last",
            "duration_note": "Duration is estimated from frame count and nominal FPS; timestamps use decoder timing when available."}


def inspect_video(path):
    with path.open('rb') as handle:
        header = handle.read(12)
    if len(header) < 12 or header[4:8] != b'ftyp':
        raise InvalidMedia("Upload an actual MP4 file; changing the extension does not convert a video.")
    cap = capture(path)
    try:
        info = metadata(cap)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise InvalidMedia("Video contains no decodable first frame.")
        return info, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def sampled_frames(path):
    """Decode sequentially, retaining at most one full frame between yields.

    Reject truncated streams instead of silently reporting incomplete coverage.
    """
    cap = capture(path)
    try:
        info = metadata(cap)
        indices = set(sample_indices(info['total_frames']))
        previous_pts = -1.0
        previous_time = -1.0
        for index in range(info['total_frames']):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise InvalidMedia("Video ended before its declared frame count; export a new MP4 and try again.")
            h, w = frame.shape[:2]
            if w*h > 1920*1080 or max(w,h) > 1920:
                raise InvalidMedia("Decoded video frame exceeds the Full HD limit.")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            valid_pts = math.isfinite(pts) and pts >= 0 and (index == 0 or pts > previous_pts)
            timestamp = pts if valid_pts else index/info['fps']
            if timestamp <= previous_time:
                raise InvalidMedia('Video timestamps are inconsistent. Export a constant-frame-rate MP4 and try again.')
            previous_time = timestamp
            if timestamp > MAX_SECONDS:
                raise InvalidMedia("Decoded timestamps exceed the 30 second limit.")
            if valid_pts:
                previous_pts = pts
            if index in indices:
                yield index, round(timestamp, 4), ('decoder' if valid_pts else 'nominal_fps_estimate'), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # Metadata must not hide extra frames beyond the declared duration/count.
        if cap.read()[0]:
            raise InvalidMedia("Video frame count disagrees with the stream. Export a new MP4 and try again.")
    finally:
        cap.release()
