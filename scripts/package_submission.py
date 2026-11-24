"""Package an explicit source/public-demo allowlist. Never bundles user history."""
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.version import APP_VERSION

SKIP = {'__pycache__','.pytest_cache','node_modules','.npm-cache','.git','.venv'}


def submission_files():
    files = []
    for folder in ['backend','research','scripts','tests','docs','frontend/src','frontend/dist']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and not SKIP.intersection(path.relative_to(ROOT).parts) and path.resolve().is_relative_to(ROOT):
                files.append(path)
    for name in ['README.md','QUICKSTART.md','Start VeriTrace.cmd','.gitignore','requirements.txt','requirements-lock.txt',
                 'frontend/package.json','frontend/package-lock.json','frontend/vite.config.js','frontend/index.html',
                 'data/samples/astronaut.png','data/samples/video-demo.mp4','output/pdf/day4-sample-report.pdf']:
        path = ROOT/name
        if path.is_file(): files.append(path)
    return sorted(set(files))


def main():
    output = ROOT/'output/submission'
    output.mkdir(parents=True,exist_ok=True)
    archive = output/f'VeriTrace-v{APP_VERSION}-submission.zip'
    files = submission_files()
    assert files and (ROOT/'frontend/dist/index.html') in files
    checksums = {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    assert not any('history.sqlite' in name or name.startswith(('data/uploads/','models/','.venv/')) for name in checksums)
    manifest = {'version':APP_VERSION,'packaged_at':datetime.now(timezone.utc).isoformat(),
                'scope':'Source, built UI, public demo assets and documentation. No saved user analyses, installed dependencies or model weights.',
                'sha256':checksums}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files: bundle.write(path,'VeriTrace/'+path.relative_to(ROOT).as_posix())
        bundle.writestr('VeriTrace/SUBMISSION_MANIFEST.json',json.dumps(manifest,indent=2))
    # Verify every packaged byte against its manifest before handing it over.
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for name, expected in checksums.items():
            assert hashlib.sha256(bundle.read('VeriTrace/'+name)).hexdigest() == expected
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix('.zip.sha256').write_text(f'{checksum}  {archive.name}\n',encoding='ascii')
    print(f'Verified {len(files)} files; {archive.stat().st_size:,} bytes')
    print(archive)


if __name__ == '__main__':
    main()
