"""Run the C++ TLLM loader against the frozen F03 exports; no PyTorch required."""
import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts/inference/f03_base_v1'
PIN = ROOT / 'docs/evidence/F03_T03_validation.json'
SOURCES = ('CMakeLists.txt', 'include/data/config.hpp', 'src/core/config.cpp',
           'include/data/weights.hpp', 'src/inference/weights.cpp',
           'src/inference/weights_cli.cpp', 'tests/unit/test_weights.cpp',
           'scripts/verify_tllm_loader.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(artifacts, exe):
    pins = json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    manifest_path = artifacts / 'manifest.json'
    require(file_sha(manifest_path) == pins['manifest.json'], 'frozen manifest mismatch')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    require(set(manifest['models']) == {'trained', 'tiny_random', 'tiny_window8'}, 'unexpected models')
    models = {}
    with tempfile.TemporaryDirectory(prefix='data_tllm_') as tmp:
        for name, meta in manifest['models'].items():
            root = artifacts / name
            weights = root / 'weights.bin'
            audit_path = root / 'weights_audit.json'
            expected_sha = pins[f'{name}/weights.bin']
            require(file_sha(weights) == expected_sha == meta['weights_sha256'], f'{name}: weights hash')
            require(file_sha(audit_path) == pins[f'{name}/weights_audit.json'], f'{name}: audit hash')
            audit = json.loads(audit_path.read_text(encoding='utf-8'))
            dump = Path(tmp) / f'{name}.bin'
            p = subprocess.run([str(exe), str(weights), '--roundtrip', str(dump)], check=True, capture_output=True, text=True)
            report = json.loads(p.stdout)
            require(report['config'] == meta['config'], f'{name}: config mismatch')
            require(report['parameters'] == audit['parameters'] == meta['parameters'], f'{name}: parameter count')
            require(report['bytes'] == audit['bytes'] == weights.stat().st_size == dump.stat().st_size, f'{name}: byte count')
            require(file_sha(dump) == expected_sha == audit['sha256'], f'{name}: C++ roundtrip hash')
            expected = audit['tensors']
            require(len(report['tensors']) == len(expected), f'{name}: tensor count')
            with dump.open('rb') as f:
                for actual, ref in zip(report['tensors'], expected):
                    require(actual == {k:v for k,v in ref.items() if k != 'sha256'}, f'{name}: layout {ref["name"]}')
                    f.seek(actual['offset_bytes'])
                    require(sha(f.read(actual['bytes'])) == ref['sha256'], f'{name}: tensor bytes {ref["name"]}')
            models[name] = {'config': report['config'], 'parameters': report['parameters'], 'bytes': report['bytes'],
                            'tensors_verified': len(expected), 'weights_sha256': expected_sha, 'roundtrip_sha256': file_sha(dump)}
            print(f'PASS: {name}: {len(expected)} tensors, {report["parameters"]} parameters, exact roundtrip {expected_sha}')
    return {'schema_version': 1, 'platform': platform.platform(), 'python': platform.python_version(),
            'executable_sha256': file_sha(exe), 'input_manifest_sha256': file_sha(manifest_path),
            'source_sha256_lf': {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
            'models': models, 'total_tensors_verified': sum(m['tensors_verified'] for m in models.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, default=ARTIFACTS)
    p.add_argument('--build-dir', type=Path, default=ROOT/'build')
    p.add_argument('--out', type=Path, default=ROOT/'docs/evidence/F04_T01_loader_windows.json')
    a = p.parse_args()
    require(not a.out.exists(), f'report already exists: {a.out}')
    exe = a.build_dir / ('data_weights_info.exe' if platform.system() == 'Windows' else 'data_weights_info')
    result = verify(a.artifacts.resolve(), exe.resolve())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    print(f'PASS: {result["total_tensors_verified"]} tensors verified; report: {a.out}')


if __name__ == '__main__':
    main()
