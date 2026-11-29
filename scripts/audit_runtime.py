"""Query public PyPI advisories for installed runtime versions; fail on gaps."""
import argparse
import concurrent.futures
import importlib.metadata
import json
from pathlib import Path
import httpx


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--site-packages',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    packages=sorted({(d.metadata['Name'],d.version.split('+')[0]) for d in importlib.metadata.distributions(path=[args.site_packages])})
    def check(package):
        name,version=package
        try:
            response=httpx.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30)
            response.raise_for_status()
            issues=[v for v in response.json().get('vulnerabilities',[]) if not v.get('withdrawn')]
            return {'package':name,'version':version,'advisories':issues}
        except Exception as exc:
            return {'package':name,'version':version,'error':str(exc)}
    with concurrent.futures.ThreadPoolExecutor(6) as pool: results=list(pool.map(check,packages))
    summary={'source':'PyPI release vulnerability records; not a container/OS audit or a security guarantee',
             'packages':len(results),'packages_with_advisories':sum(bool(r.get('advisories')) for r in results),
             'lookup_errors':sum('error' in r for r in results),'results':results}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}))
    for row in results:
        if row.get('advisories'): print(row['package'],row['version'],[v['id'] for v in row['advisories']])
        if row.get('error'): print(row['package'],row['error'])
    return int(bool(summary['lookup_errors'] or summary['packages_with_advisories']))


if __name__=='__main__': raise SystemExit(main())
