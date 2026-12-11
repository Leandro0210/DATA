"""Verify local export against terminal evidence and distributed sources."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/football_small_v1_tokens'
REPEAT = DATA.with_name(DATA.name + '_repeat')
E = json.loads((ROOT / 'docs/evidence/F02_T05_export_reported.json').read_text(encoding='utf-8'))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def main():
    for name, expected in E['expected_source_sha256_lf'].items():
        require(sha((ROOT/name).read_bytes().replace(b'\r\n', b'\n')) == expected, name)
        print('PASS:', name)
    m = (DATA/'manifest.json').read_bytes()
    require(sha(m) == E['report']['manifest_sha256'], 'manifest hash')
    require(json.loads(m) == E['manifest'], 'manifest content')
    require(json.loads((DATA/'report.json').read_bytes()) == E['report'], 'original diagnostic report')
    require(m == (REPEAT/'manifest.json').read_bytes(), 'repeat manifest')
    for name, digest in E['manifest']['files'].items():
        b = (DATA/name).read_bytes()
        require(sha(b) == digest and b == (REPEAT/name).read_bytes(), name)
        print('PASS:', name)
    for folder in (DATA, REPEAT):
        subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/export_bpe_dataset.py'), '--out', str(folder), '--verify-only'], cwd=ROOT, check=True)
    prompt = ROOT/'artifacts/bpe/prompt_demo'
    p = E['validation']['prompt']
    expected = p['text'].encode('utf-8')
    require((prompt/'prompt.txt').read_bytes() == (prompt/'decoded.txt').read_bytes() == expected, 'prompt roundtrip')
    require((prompt/'prompt.bin').read_bytes() == b''.join(t.to_bytes(2,'little') for t in p['tokens']), 'prompt tokens')
    print('PASS: exact prompt and token IDs')
    print('F02-T05 validation complete')

if __name__ == '__main__':
    main()
