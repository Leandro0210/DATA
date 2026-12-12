"""Audit original F04-T03 reports and frozen references (stdlib only)."""
import json
import math
import platform
from verify_cpu_transformer import ROOT, ARTIFACTS, PIN, MODELS, SOURCES, ATOL, RTOL, inputs, argmax, compare
from verify_tllm_loader import file_sha, sha, require


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lf_sha(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))


def metrics(m, n, ref=None):
    require(m['values'] == n and n > 0, 'value count')
    err, rmse, frac = (m[k] for k in ('max_abs', 'rmse', 'max_tolerance_fraction'))
    require(all(math.isfinite(x) and x >= 0 for x in (err, rmse, frac)), 'nonfinite/negative metric')
    require(err / math.sqrt(n) <= rmse + 1e-14 and rmse <= err + 1e-14, 'RMSE bounds')
    require(frac <= 1 and frac <= err / ATOL + 1e-12, 'tolerance fraction')
    if ref is not None:
        require(len(ref) == n and all(math.isfinite(x) for x in ref), 'reference values')
        require(err / (ATOL + RTOL * max(abs(x) for x in ref)) <= frac + 1e-12, 'tolerance lower bound')


def verify_report(report, hashes, manifest):
    require(report['schema_version'] == 1 and (report['atol'], report['rtol']) == (ATOL, RTOL), 'schema/tolerance')
    require(report['artifact_sha256'] == hashes, 'artifact hashes')
    expected = []
    for name in MODELS:
        cfg = manifest['models'][name]['config']
        official = read(ARTIFACTS / name / 'reference.json')
        incr = read(ARTIFACTS / name / 'incremental_reference.json')
        require(official['config'] == incr['config'] == cfg, 'config')
        for family, entries, key in [('official', official['entries'], 'last_logits'), ('incremental_prefill', incr['cases'], 'prefill_logits')]:
            for i, e in enumerate(entries):
                expected.append((name, family, i, e['prompt'], e[key]))
    require(len(report['cases']) == len(expected) == 29, 'case count')
    for c, (name, family, i, tokens, ref) in zip(report['cases'], expected):
        require((c['model'], c['family'], c['index'], c['tokens']) == (name, family, i, tokens), 'case identity')
        require(c['argmax'] == c['reference_argmax'] == argmax(ref), 'argmax')
        metrics(c, 1024, ref)
    require(report['vectors_verified'] == 29 and report['values_verified'] == sum(c['values'] for c in report['cases']) == 29696, 'totals')
    for k in ('max_abs', 'max_tolerance_fraction'):
        require(report[k] == max(c[k] for c in report['cases']), 'global ' + k)
    require(len(report['consistency']) == len(MODELS), 'consistency count')
    for c, name in zip(report['consistency'], MODELS):
        cfg = manifest['models'][name]['config']; ctx = cfg['context']; vocab = cfg['vocab_size']
        require(c['model'] == name and c['context'] == ctx and c['full_shape'] == [ctx, vocab], 'full shape')
        require(c['repeat_exact'] is True and c['prefix_length'] == 8, 'repeat/prefix')
        for k, n in [('last_row', vocab), ('prefix', 8 * vocab)]:
            metrics(c[k], n)
            require(c[k]['max_abs'] == c[k]['rmse'] == c[k]['max_tolerance_fraction'] == 0, 'reported exact consistency')


def main():
    e = ROOT / 'docs/evidence'
    meta = read(e / 'F04_T03_validation.json')
    w = read(e / 'F04_T03_forward_windows.json'); l = read(e / 'F04_T03_forward_linux.json'); f = read(e / 'F04_T03_full_logits_linux.json')
    require(w == meta['windows_report'], 'Windows report differs from terminal JSON')
    for name, key in [('F04_T03_forward_linux.json', 'linux_report_sha256_lf'), ('F04_T03_full_logits_linux.json', 'full_logits_linux_sha256_lf')]:
        require(lf_sha(e / name) == meta[key], 'evidence digest ' + name)
    require(w['source_sha256_lf'] == l['source_sha256_lf'] and set(w['source_sha256_lf']) == set(SOURCES), 'source set/digests')
    for n, h in w['source_sha256_lf'].items():
        require(lf_sha(ROOT / n) == h, 'source hash ' + n)
        print('PASS: source', n)
    hashes = inputs(ARTIFACTS); manifest = read(ARTIFACTS / 'manifest.json')
    for name, report in [('Windows', w), ('Linux', l)]:
        verify_report(report, hashes, manifest)
        print(f'PASS: {name}: 29 vectors, 29696 logits, max abs={report["max_abs"]:.9g}')
    pins = read(PIN)['artifact_members_sha256']; all_hashes = dict(hashes)
    for name in MODELS:
        n = f'{name}/model.pt'; all_hashes[n] = file_sha(ARTIFACTS / n)
        require(all_hashes[n] == pins[n], 'PyTorch model hash ' + n)
    require(f['artifact_sha256'] == all_hashes and (f['atol'], f['rtol']) == (ATOL, RTOL), 'full audit artifacts/tolerances')
    require(f['script_sha256'] == lf_sha(ROOT / 'scripts/check_cpu_forward_full.py') and f['executable_sha256'] == l['executable_sha256'], 'full audit source/executable')
    require(len(f['cases']) == 3, 'full case count')
    for c, name in zip(f['cases'], MODELS):
        cfg = manifest['models'][name]['config']; shape = [cfg['context'], cfg['vocab_size']]
        require(c['model'] == name and c['shape'] == shape, 'full case shape')
        metrics(c, math.prod(shape))
    require(f['values_verified'] == sum(c['values'] for c in f['cases']) == 327680 and f['max_abs'] == max(c['max_abs'] for c in f['cases']), 'full totals')
    print('PASS: independent Linux full-forward audit: 327680 logits')
    p = meta['prompt_cross_platform']; gpath = ARTIFACTS / 'trained/generation.json'
    require(file_sha(gpath) == pins['trained/generation.json'], 'generation hash')
    g = read(gpath)
    require(p['tokens'] == g['prompt_ids'] and p['windows_output']['shape'] == p['linux_output']['shape'] == [1,1024], 'prompt identity')
    require(compare(p['windows_output'], p['linux_output'], ATOL, RTOL) == p['metrics'], 'prompt metric')
    require(p['argmax'] == argmax(p['windows_output']['values']) == argmax(p['linux_output']['values']) == g['generated_ids'][0] == 263, 'prompt argmax')
    print('PASS: captured Windows/Linux prompt: 1024 logits, argmax 263')
    if platform.system() == 'Windows':
        require(file_sha(ROOT / 'build/data_cpu_transformer_cli.exe') == w['executable_sha256'], 'original Windows executable changed')
        print('PASS: original Windows executable SHA-256')
    else:
        print('NOTE: Windows executable hash not checked on this host')
    print('F04-T03 validation complete')


if __name__ == '__main__':
    main()
