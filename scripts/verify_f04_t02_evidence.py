"""Audit F04-T02 reports on their original source snapshot, without PyTorch."""
import json
import math
import platform
from verify_cpu_ops import ROOT, ARTIFACTS, PIN, FIXTURE, FIXTURE_SHA256, SOURCES, STAGES, sha, file_sha, require


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lf_sha(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))


def verify_report(report, ref):
    require(report['schema_version'] == 1, 'report schema')
    require(report['atol'] == ref['atol'] == 0.001 and report['rtol'] == ref['rtol'] == 0.0001, 'tolerance drift')
    require(len(report['cases']) == len(ref['cases']) == 6, 'case count')
    total = stages = 0
    maximum = 0.0
    for case, expected in zip(report['cases'], ref['cases']):
        require(case['model'] == expected['model'] and case['tokens'] == expected['tokens'], 'case identity')
        require(set(case['stages']) == set(expected['stages']) == set(STAGES), 'stage identity')
        for name, metrics in case['stages'].items():
            values = expected['stages'][name]['values']
            n = metrics['values']
            require(n == math.prod(expected['stages'][name]['shape']) == len(values) and n > 0, 'value count')
            err, rmse, frac = (metrics[k] for k in ('max_abs', 'rmse', 'max_tolerance_fraction'))
            require(all(math.isfinite(x) and x >= 0 for x in (err, rmse, frac)), 'invalid metric')
            require(rmse <= err + 1e-15 and rmse + 1e-15 >= err / math.sqrt(n), 'RMSE bound')
            require(frac <= 1.0, 'tolerance exceeded')
            limit_max = report['atol'] + report['rtol'] * max(abs(v) for v in values)
            require(err / limit_max <= frac + 1e-12 and frac <= err / report['atol'] + 1e-12, 'tolerance fraction bound')
            total += n
            stages += 1
        require(case['max_abs'] == max(x['max_abs'] for x in case['stages'].values()), 'case maximum')
        maximum = max(maximum, case['max_abs'])
    require(total == report['values_verified'] == 100928, 'total values')
    require(stages == report['stages_verified'] == 96, 'total stages')
    require(maximum == report['max_abs'], 'global maximum')


def main():
    e = ROOT / 'docs/evidence'
    meta = read(e / 'F04_T02_validation.json')
    w = read(e / 'F04_T02_ops_windows.json')
    l = read(e / 'F04_T02_ops_linux.json')
    require(w == meta['windows_report'], 'Windows report differs from reported JSON')
    require(lf_sha(e / 'F04_T02_ops_linux.json') == meta['linux_report_sha256_lf'], 'Linux report hash')
    for k in ('schema_version', 'source_sha256_lf', 'fixture_sha256', 'input_manifest_sha256', 'weights_sha256', 'atol', 'rtol'):
        require(w[k] == l[k], 'cross-platform mismatch: ' + k)
    require(set(w['source_sha256_lf']) == set(SOURCES), 'source list')
    for n,h in w['source_sha256_lf'].items():
        require(lf_sha(ROOT / n) == h, 'source hash: ' + n)
        print('PASS: source', n)
    require(lf_sha(FIXTURE) == w['fixture_sha256'] == FIXTURE_SHA256, 'fixture hash')
    ref = read(FIXTURE)
    pins = read(PIN)['artifact_members_sha256']
    require(file_sha(ARTIFACTS / 'manifest.json') == ref['input_manifest_sha256'] == w['input_manifest_sha256'] == pins['manifest.json'], 'manifest hash')
    require(ref['weights_sha256'] == w['weights_sha256'], 'fixture weights')
    require(set(w['weights_sha256']) == {'trained', 'tiny_random', 'tiny_window8'}, 'model set')
    for n,h in w['weights_sha256'].items():
        require(file_sha(ARTIFACTS / n / 'weights.bin') == h == pins[n + '/weights.bin'], 'weights hash: ' + n)
        print('PASS: frozen weights', n)
    for name, report in [('Windows',w), ('Linux',l)]:
        verify_report(report,ref)
        print(f'PASS: {name}: 96 stages, 100928 values, max abs={report["max_abs"]:.9g}')
    if platform.system() == 'Windows':
        require(file_sha(ROOT / 'build/data_cpu_ops_probe.exe') == w['executable_sha256'], 'original Windows executable changed')
        print('PASS: original Windows executable SHA-256')
    else:
        print('NOTE: Windows executable hash not checked on this host')
    print('F04-T02 validation complete')


if __name__ == '__main__':
    main()
