"""Install the small official OpenCV YuNet model with a fixed SHA-256."""
import hashlib
from pathlib import Path
import httpx

REVISION = '48b10fa505aeb51fbd127fc60a5c660040e823b7'
SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / 'models/face-features'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'yunet.onnx'
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        print('YuNet checksum verified'); return
    url = f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{REVISION}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
    response = httpx.get(url, follow_redirects=True, timeout=45)
    response.raise_for_status()
    if len(response.content) != 232589 or hashlib.sha256(response.content).hexdigest() != SHA256:
        raise RuntimeError('YuNet model checksum mismatch')
    path.write_bytes(response.content)
    license_url = f'https://raw.githubusercontent.com/opencv/opencv_zoo/{REVISION}/models/face_detection_yunet/LICENSE'
    license_response = httpx.get(license_url, follow_redirects=True, timeout=30)
    license_response.raise_for_status()
    (directory / 'LICENSE').write_bytes(license_response.content)
    print('Installed verified YuNet model: 232,589 bytes')


if __name__ == '__main__':
    main()
