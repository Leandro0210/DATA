"""Audit F05-T01 frozen evidence; default checks the original Windows run.

--linux-only validates the Linux evidence without claiming Windows validation.
No reports are regenerated or modified.
"""
import argparse
import json
import math
import platform
from pathlib import Path
from verify_cpu_ops_mt import WORKERS, SOURCES
from verify_cpu_ops import FIXTURE, STAGES
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require, sha

EVIDENCE = ROOT / 'docs/evidence'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lf_sha(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))


def audit(report, summary, fixture, recorded_rows=None):
    require({k: v for k, v in report.items() if k != 'cases'} == summary,
            'report summary differs from frozen evidence')
    require(report['workers'] == list(WORKERS) and report['invalid_cli_rejected'] == 6,
            'worker or negative-case coverage')
    require(report['atol'] == 0.001 and report['rtol'] == 0.0001, 'tolerance drift')
    expected = [(c, w) for c in fixture['cases'] for w in WORKERS]
    cases = report['cases']
    require(len(cases) == len(expected) == 30, 'case count')
    stages = values = 0
    maxima = []
    max_fraction = 0.0
    for i, (case, (ref, workers)) in enumerate(zip(cases, expected)):
        label = f"{ref['model']} N={len(ref['tokens'])} workers={workers}"
        require((case['model'], case['tokens'], case['workers']) ==
                (ref['model'], ref['tokens'], workers), f'{label}: case identity')
        require(case['repeat_exact'] is True, f'{label}: repeat')
        require(set(case['stages']) == set(ref['stages']) == set(STAGES), f'{label}: stages')
        errors = []
        for name, metrics in case['stages'].items():
            n = math.prod(ref['stages'][name]['shape'])
            require(set(metrics) == {'pytorch', 'sequential'}, f'{label}: comparisons')
            for kind, stats in metrics.items():
                require(set(stats) == {'values', 'max_abs', 'rmse', 'max_tolerance_fraction'},
                        f'{label} {name}: metric schema')
                require(stats['values'] == n, f'{label} {name}: size')
                a, r, f = (stats[k] for k in ('max_abs', 'rmse', 'max_tolerance_fraction'))
                require(all(math.isfinite(x) and x >= 0 for x in (a, r, f)) and
                        r <= a and f <= 1, f'{label} {name}: invalid error metrics')
                if kind == 'sequential':
                    require(a == r == f == 0, f'{label} {name}: not exact vs seq')
                else:
                    require(r + 1e-15 >= a / math.sqrt(n), f'{label} {name}: inconsistent RMSE')
                    errors.append(a)
                    max_fraction = max(max_fraction, f)
            stages += 1
            values += n
        maximum = max(errors)
        require(case['max_abs_pytorch'] == maximum and case['max_abs_sequential'] == 0,
                f'{label}: case maxima')
        if recorded_rows is not None:
            require(recorded_rows[i] == {'model': case['model'], 'n': len(case['tokens']),
                    'workers': workers, 'pytorch_9g': format(maximum, '.9g'), 'sequential_9g': '0'},
                    f'{label}: terminal mismatch')
        maxima.append(maximum)
    require(stages == report['stages_verified'] == 480 and
            values == report['values_verified'] == 504640, 'aggregate coverage')
    require(max(maxima) == report['max_abs_pytorch'] and report['max_abs_sequential'] == 0,
            'aggregate maxima')
    print(f"PASS: {report['platform']}: 30 cases, {stages} stages, {values} values per comparison, "
          f"max abs PyTorch={max(maxima):.9g}, seq exact, tolerance fraction={max_fraction:.9g}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--linux-only', action='store_true')
    p.add_argument('--build-dir', type=Path, default=ROOT/'build')
    p.add_argument('--artifacts', type=Path, default=ARTIFACTS)
    a = p.parse_args()
    meta = read_json(EVIDENCE/'F05_T01_validation.json')
    win = meta['windows_terminal_summary']
    linux = meta['linux_summary']
    require(win['source_sha256_lf'] == linux['source_sha256_lf'] and
            set(win['source_sha256_lf']) == set(SOURCES) and len(SOURCES) == 18, 'source set')
    for n, h in win['source_sha256_lf'].items():
        require(lf_sha(ROOT/n) == h, f'source changed: {n}')
        print(f'PASS: source {n}')
    for n, h in meta['linux_evidence_sha256_lf'].items():
        require(lf_sha(EVIDENCE/n) == h, f'Linux evidence changed: {n}')
    require(lf_sha(FIXTURE) == win['fixture_sha256'] == linux['fixture_sha256'], 'fixture hash')
    fixture = read_json(FIXTURE)
    pins = read_json(PIN)['artifact_members_sha256']
    require(file_sha(a.artifacts/'manifest.json') == win['input_manifest_sha256'] ==
            linux['input_manifest_sha256'] == pins['manifest.json'], 'manifest hash')
    require(win['weights_sha256'] == linux['weights_sha256'] == fixture['weights_sha256'], 'weights identity')
    for model, h in win['weights_sha256'].items():
        require(file_sha(a.artifacts/model/'weights.bin') == h == pins[f'{model}/weights.bin'], 'weights hash')
        print(f'PASS: frozen weights {model}')
    audit(read_json(EVIDENCE/'F05_T01_ops_mt_linux.json'), linux, fixture)
    tests = read_json(EVIDENCE/'F05_T01_tests_linux.json')['commands']
    for k in ('strict', 'ubsan', 'tsan'):
        require(tests[k]['compile_exit'] == tests[k]['run_exit'] == 0 and
                'PASS: pool and ops' in tests[k]['output'], f'{k} evidence')
    print('PASS: frozen Linux synthetic strict/UBSan/TSAN evidence')
    suffix = '' if a.linux_only else '.exe'
    if not a.linux_only:
        require(platform.system() == 'Windows', 'Windows audit requires Windows; use --linux-only for Linux evidence')
        audit(read_json(EVIDENCE/'F05_T01_ops_mt_windows.json'), win, fixture, meta['windows_terminal_rows'])
    summary = linux if a.linux_only else win
    for exe, key in [('data_cpu_ops_mt_probe','executable_sha256'),
                     ('data_cpu_ops_probe','sequential_executable_sha256')]:
        require(file_sha(a.build_dir/(exe+suffix)) == summary[key], f'original executable hash: {exe}')
    print('PASS: original executable hashes')
    print('F05-T01 Linux evidence audit complete (Windows not checked)' if a.linux_only else
          'F05-T01 validation complete')


if __name__ == '__main__':
    main()
