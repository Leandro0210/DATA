"""Audit F05-T03 evidence without reconstructing missing Windows raw data."""
import argparse
import json
import math
import platform
from pathlib import Path
from benchmark_cpu_inference import (
    ROOT, ARTIFACTS, BENCH_SOURCES, audit_rows, settings, verify_report,
    file_sha, sha, require,
)

def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))

def lf_hash(path):
    return sha(path.read_bytes().replace(b'\r\n',b'\n'))

def printed(report):
    result=[]
    for g in report['summary']:
        a,b=g['prefill_ms'],g['decode_ms_per_token']
        result.append(dict(prompt=g['prompt'],workers=g['workers'],
                           prefill_ms=f"{a['median']:.4f}",
                           decode_ms_per_token=f"{b['median']:.4f}",
                           prefill_speedup=f"{a['speedup_vs_seq']:.3f}",
                           decode_speedup=f"{b['speedup_vs_seq']:.3f}"))
    return result

def check_raw(r):
    require(audit_rows(r['rows'],r['lengths'],r['runs'],r['warmup'],
                       r['decode_steps'],r['config'])==r['summary'],'recomputed summary')
    require(sum(x['logits_verified'] for x in r['rows'])==r['logits_verified']
            and r['max_abs_sequential']==0,'correctness counts')

def compare_printed(report, frozen):
    for k in ('measured_runs','warmup_runs','logits_verified','artifact_sha256'):
        require(report[k]==frozen[k],f'Windows {k}')
    require(printed(report)==frozen['printed_summary'],'Windows printed medians/speedups mismatch')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--linux-only',action='store_true',
                   help='audit archived Linux and Windows terminal summaries, not Windows raw reports or exe')
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    args=p.parse_args()
    e=read('docs/evidence/F05_T03_validation.json')
    require(e['schema_version']==1,'validation schema')
    require(set(e['source_sha256_lf'])==set(BENCH_SOURCES),'source set')
    for n,h in e['source_sha256_lf'].items():
        require(lf_hash(ROOT/n)==h,'source '+n)
    print('PASS: 37 benchmark source hashes')
    for mode in ('smoke','formal'):
        for n,h in e['windows'][mode]['artifact_sha256'].items():
            require(file_sha(args.artifacts/n)==h,'artifact '+n)
        rows=e['windows'][mode]['printed_summary']
        _,lengths,runs,warmup,steps=settings(mode=='smoke')
        require([(r['prompt'],r['workers']) for r in rows]==
                [(n,w) for n in lengths for w in (0,1,2,4,8,16)],'printed schedule')
        for r in rows:
            base=next(x for x in rows if x['prompt']==r['prompt'] and x['workers']==0)
            for latency,speedup in (('prefill_ms','prefill_speedup'),('decode_ms_per_token','decode_speedup')):
                x,y,v=float(base[latency]),float(r[latency]),float(r[speedup])
                require(all(math.isfinite(z) and z>0 for z in (x,y,v)) and y>.00005,'printed timing')
                # Allow rounding intervals of 4 decimal latency and 3 decimal speedup.
                require((x-.00005)/(y+.00005)<=v+.0005 and
                        (x+.00005)/(y-.00005)>=v-.0005,'printed speedup arithmetic')
    print('PASS: frozen inputs and 42 printed Windows summary rows')
    smoke='docs/evidence/F05_T03_cpu_smoke_linux.json'
    tests='docs/evidence/F05_T03_tests_linux.json'
    require(lf_hash(ROOT/smoke)==e['linux_smoke_sha256_lf'],'Linux smoke hash')
    require(lf_hash(ROOT/tests)==e['linux_tests_sha256_lf'],'Linux tests hash')
    l=read(smoke); t=read(tests)
    require(l['source_sha256_lf']==e['source_sha256_lf'],'Linux source pins')
    require(l['artifact_sha256']==e['windows']['smoke']['artifact_sha256'],'Linux inputs')
    require((l['measured_runs'],l['warmup_runs'],l['logits_verified'])==(24,12,184320),'Linux counts')
    check_raw(l)
    d=t['base_diagnostic']
    require(d['classification'].startswith('diagnostic only') and d['logits_verified']==122880,'base diagnostic')
    require(t['strict']['exit']==0 and t['bpe_tsan']['compile_exit']==0 and t['bpe_tsan']['run_exit']==0,'Linux strict/TSAN')
    for n,h in t['bpe_tsan']['source_sha256_lf'].items():
        require(lf_hash(ROOT/n)==h,'TSAN source '+n)
    print('PASS: archived Linux smoke recomputed, base diagnostic and BPE TSAN evidence')
    if args.linux_only:
        print('LIMIT: Windows raw reports and executable not audited here')
        return
    require(platform.system()=='Windows','Windows audit requires original Windows executable; use --linux-only for archived evidence')
    for mode,kind in (('smoke','smoke'),('formal','benchmark')):
        r=read(f'docs/evidence/F05_T03_cpu_{kind}_windows.json')
        require(r['mode']==mode and r['environment']['platform'].startswith('Windows'),'Windows mode/platform')
        verify_report(r,args.artifacts.resolve(),args.build_dir.resolve())
        compare_printed(r,e['windows'][mode])
        print(f"PASS: Windows {mode}, {r['measured_runs']} measured + {r['warmup_runs']} warmup, {r['logits_verified']} logits, printed summary exact")
    print('F05-T03 validation complete')

if __name__=='__main__':
    main()
