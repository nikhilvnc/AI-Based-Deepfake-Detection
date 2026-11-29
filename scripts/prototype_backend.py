"""Run a protected prototype on loopback, isolated from existing analysis history."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / '.env.prototype'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--initialize', action='store_true')
    args = parser.parse_args()
    if args.initialize:
        if not CONFIG.exists():
            CONFIG.write_text(json.dumps({
                'VERITRACE_ENV':'production',
                'VERITRACE_USERNAME':'prototype-gateway',
                'VERITRACE_PASSWORD':secrets.token_urlsafe(48),
                'VERITRACE_PUBLIC_ORIGIN':'https://veritrace-deepfake-detection.vercel.app',
                'VERITRACE_DATA_DIR':str(ROOT/'data/prototype'),
                'HF_HUB_OFFLINE':'1', 'HF_HUB_DISABLE_TELEMETRY':'1',
            }, indent=2), encoding='utf-8')
        print('Prototype settings ready; secrets are stored only in ignored .env.prototype.')
        return
    os.environ.update(json.loads(CONFIG.read_text(encoding='utf-8')))
    sys.path.insert(0,str(ROOT))
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=8001,workers=1,
                limit_concurrency=16,proxy_headers=False,timeout_graceful_shutdown=120)

if __name__ == '__main__':
    main()
