"""Verify F04-T01 reports and frozen inputs without PyTorch. Run on F04-T01 snapshot."""
import hashlib
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, normalize=False):
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b'\r\n', b'\n') if normalize else data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root=ROOT):
    e = root / 'docs/evidence'
    m = read(e / 'F04_T01_validation.json')
    w = read(e / 'F04_T01_loader_windows.json')
    l = read(e / 'F04_T01_loader_linux.json')
    require(w == m['windows_report'], 'Windows report mismatch')
    require(digest(e / 'F04_T01_loader_linux.json', True) == m['linux_report_sha256_lf'], 'Linux report hash')
    for k in ('schema_version', 'source_sha256_lf', 'input_manifest_sha256', 'models', 'total_tensors_verified'):
        require(w[k] == l[k], k)
    for n, h in w['source_sha256_lf'].items():
        require(digest(root / n, True) == h, n)
        print('PASS: source', n)
    a = root / 'artifacts/inference/f03_base_v1'
    require(digest(a / 'manifest.json') == w['input_manifest_sha256'], 'manifest hash')
    for n, info in w['models'].items():
        path = a / n / 'weights.bin'
        audit_path = a / n / 'weights_audit.json'
        require(digest(path) == info['weights_sha256'] == info['roundtrip_sha256'], n)
        require(path.stat().st_size == info['bytes'] == 36 + 4 * info['parameters'], n + ' size')
        require(digest(audit_path) == m['artifact_audit_sha256'][n + '/weights_audit.json'], n + ' audit')
        audit = read(audit_path)
        require(len(audit['tensors']) == info['tensors_verified'], n + ' tensor count')
        with path.open('rb') as f:
            for t in audit['tensors']:
                f.seek(t['offset_bytes'])
                require(hashlib.sha256(f.read(t['bytes'])).hexdigest() == t['sha256'], n + '/' + t['name'])
        print('PASS: model', n, info['tensors_verified'], 'tensors')
    require(sum(x['tensors_verified'] for x in w['models'].values()) == w['total_tensors_verified'] == 172, 'total tensors')
    if platform.system() == 'Windows':
        require(digest(root / 'build/data_weights_info.exe') == w['executable_sha256'], 'original Windows executable changed')
        print('PASS: original Windows executable SHA-256')
    else:
        print('NOTE: Windows executable hash not checked on this host')
    print('F04-T01 validation complete')


if __name__ == '__main__':
    verify()
