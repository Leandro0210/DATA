"""Fetch immutable course sources, verify Git blob IDs, never overwrite edits."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'reference' / 'upstream_manifest.json'
DEST = ROOT / 'reference' / 'upstream'

def blob_id(payload: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(payload)).encode('ascii') + b'\0' + payload).hexdigest()

def verify(payload, expected, path):
    actual = blob_id(payload)
    if actual != expected:
        raise ValueError(f'{path}: expected {expected}, received {actual}')

def run(verify_only=False):
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    base = f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['commit']}/"
    pending = []
    for name, expected in manifest['files'].items():
        path = DEST / name
        if path.exists():
            verify(path.read_bytes(), expected, path)
            print(f'OK existing: {name}')
        elif verify_only:
            raise FileNotFoundError(f'Missing reference: {name}')
        else:
            req = Request(base + name, headers={'User-Agent': 'DATA-academic-reference-import/0.1'})
            with urlopen(req, timeout=30) as response:
                payload = response.read()
            verify(payload, expected, name)
            pending.append((path, payload))
    # No writes until every existing/downloaded file passes integrity verification.
    for path, payload in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(payload)
        print(f'OK imported: {path.relative_to(DEST)}')
    print(f'PASS: {len(manifest["files"])} pinned course files')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    try:
        run(args.verify_only)
    except (OSError, ValueError) as exc:
        raise SystemExit(f'FAIL: {exc}') from exc
