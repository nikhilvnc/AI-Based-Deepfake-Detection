"""Generate a demo montage, not labeled deepfake evaluation data.

Optional tool: pip install imageio-ffmpeg==0.6.0 (not needed for platform use).
Uses the public scikit-image NASA astronaut sample already in data/samples.
"""
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = cv2.imread(str(ROOT/'data/samples/astronaut.png'))
    if source is None:
        raise SystemExit('Place the public astronaut smoke-test image in data/samples first.')
    source = cv2.resize(source,(512,512))
    output = ROOT/'data/samples/video-demo.mp4'
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-s', '512x512', '-r', '24', '-i', '-', '-an',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    process = subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        for index in range(144):
            # 4 seconds of a public portrait with a small pan, then 2 seconds
            # without a face to exercise unscored timeline gaps.
            if index < 96:
                shift = int(8*np.sin(index/15))
                frame = cv2.warpAffine(source,np.float32([[1,0,shift],[0,1,0]]),(512,512),borderMode=cv2.BORDER_REFLECT)
            else:
                frame = np.full_like(source,50)
                cv2.putText(frame,'NO FACE SAMPLE',(95,260),cv2.FONT_HERSHEY_SIMPLEX,.8,(180,180,180),2)
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise SystemExit('Demo encoding failed.')
    print(f'Created {output} (6 sec H.264 MP4; integration demo only)')


if __name__ == '__main__':
    main()
