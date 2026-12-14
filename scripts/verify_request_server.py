"""Run the concurrent host infrastructure stress test and pin its inputs."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / 'docs/evidence/F08_T03_validation.json'
SOURCES = ('CMakeLists.txt', 'include/data/request_server.hpp',
           'src/server/request_server.cpp', 'tests/unit/test_request_server.cpp',
           'scripts/verify_request_server.py')
EXPECTED = ('PASS: 1 clients, 12 unique completions',
            'PASS: 4 clients, 48 unique completions',
            'PASS: 16 clients, 192 unique completions',
            'PASS: FIFO, capacity, exception propagation, drain and closed rejection',
            'PASS: startup errors and invalid requests')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def prior(allow_missing=False):
    files = json.loads(PIN.read_text(encoding='utf-8'))['bundle_members_sha256']
    require(len(files) == 242, 'previous bundle count')
    missing = []
    for name, digest in files.items():
        p = ROOT / name
        require(ROOT in p.resolve().parents and not p.is_symlink(), 'unsafe member ' + name)
        if not p.is_file():
            require(allow_missing and (name.startswith('reference/upstream/') or name == 'models/bpe/cpu_seq/merges.tsv'), 'missing ' + name)
            missing.append(name)
            continue
        raw = p.read_bytes()
        if name == 'CMakeLists.txt':
            raw = raw.replace(b'\r\n', b'\n')
            marker = b'\n# F09-T01:'
            require(raw.count(marker) == 1, 'CMake marker')
            raw = raw.split(marker, 1)[0]
        if sha(raw) == digest:
            continue
        require(not name.startswith(('artifacts/', 'reference/upstream/', 'models/')) and b'\0' not in raw, 'binary drift ' + name)
        lf = raw.replace(b'\r\n', b'\n')
        require(digest in (sha(lf), sha(lf.replace(b'\n', b'\r\n'))), 'prior member drift ' + name)
    print(f'PASS: {len(files)-len(missing)}/{len(files)} prior members; {len(missing)} missing; CMake prefix preserved')
    return missing

def run(build, runs, allow_missing=False):
    require(1 <= runs <= 1000, 'runs outside 1..1000')
    missing = prior(allow_missing)
    exe = build.resolve() / ('test_request_server.exe' if platform.system() == 'Windows' else 'test_request_server')
    exe_hash = sha(exe.read_bytes())
    pins = {name: sha((ROOT/name).read_bytes().replace(b'\r\n', b'\n')) for name in SOURCES}
    for i in range(runs):
        p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        require(p.returncode == 0 and tuple(p.stdout.splitlines()) == EXPECTED and not p.stderr, f'iteration {i+1}: {p.stdout}\n{p.stderr}')
    require(sha(exe.read_bytes()) == exe_hash, 'executable changed')
    require(pins == {name: sha((ROOT/name).read_bytes().replace(b'\r\n', b'\n')) for name in SOURCES}, 'source changed')
    print(f'PASS: {runs}/{runs} stress iterations, {252*runs} client completions; 1/4/16 clients; FIFO, bounded queue, exceptions, owner and graceful shutdown')
    return dict(schema_version=1, task='F09-T01', platform=platform.platform(),
                python=platform.python_version(), runs=runs, client_completions=252*runs,
                clients=[1,4,16], requests_per_client=12, executable_sha256=exe_hash,
                source_sha256_lf=pins, prior_members=242-len(missing), missing=missing,
                stdout=list(EXPECTED), status='pass', engine='simulated')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir', type=Path, default=ROOT/'build')
    p.add_argument('--runs', type=int, default=100)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--allow-missing-local', action='store_true', help='local partial checks only; not for merge')
    a = p.parse_args()
    require(not a.out.exists(), 'report already exists')
    r = run(a.build_dir, a.runs, a.allow_missing_local)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(r, f, indent=2); f.write('\n')
    print('REPORT:', a.out)

if __name__ == '__main__':
    main()
