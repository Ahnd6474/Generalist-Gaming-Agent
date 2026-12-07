"""Read-only verification of small public game repository candidates."""
import concurrent.futures
import argparse
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import ROOT, get, atomic_json, stamp

def verify(candidate):
    result = dict(candidate)
    try:
        repo = candidate['repo']
        rev = subprocess.check_output(['git', 'ls-remote', 'https://github.com/' + repo + '.git', 'HEAD'], text=True, timeout=60).split()[0]
        result['revision'] = rev
        for path in ('LICENSE', 'LICENSE.md', 'LICENSE.txt', 'license', 'license.md', 'license.txt'):
            url = 'https://raw.githubusercontent.com/' + repo + '/' + rev + '/' + path
            try:
                raw, _ = get(url)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            if 'permission is hereby granted' in raw.decode('utf-8', errors='replace').lower():
                result.update(license='MIT', license_path=path, license_url=url, status='verified')
                return result
        result.update(status='skipped', reason='Expected MIT license text unavailable')
    except Exception as exc:
        result.update(status='skipped', reason=str(exc))
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', type=int, default=4)
    args = parser.parse_args()
    prefix = 'expansion' + str(args.round)
    candidates = json.loads((ROOT / 'research' / (prefix + '_candidates.json')).read_text(encoding='utf-8'))
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(verify, candidates):
            results.append(result)
            atomic_json(ROOT / 'research' / (prefix + '_verified.json'), dict(updated_utc=stamp(), sources=results))
            print(json.dumps(result), flush=True)
