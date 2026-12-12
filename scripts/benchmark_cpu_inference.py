"""Reproducible in-process CPU scaling benchmark; stdlib only."""
import argparse
import csv
import datetime
import io
import json
import os
import platform
import random
import statistics
import subprocess
from pathlib import Path
from verify_cpu_transformer_mt import ROOT, ARTIFACTS, SOURCES, file_sha, sha, require, inputs

WORKERS = (0, 1, 2, 4, 8, 16)  # zero denotes independent sequential backend
FIELDS = ('prompt','workers','round','warmup','prefill_ns','decode_ns','position','cache_bytes','logits_verified','output_fnv64')
BENCH_SOURCES = tuple(dict.fromkeys(SOURCES + ('src/inference/cpu_benchmark.cpp','scripts/benchmark_cpu_inference.py','tests/unit/test_cpu_benchmark.py')))


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered)-1)*q
    lo = int(pos)
    return ordered[lo]+(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])*(pos-lo)


def stats(values):
    return dict(median=statistics.median(values), p05=percentile(values,.05), p95=percentile(values,.95), minimum=min(values), maximum=max(values))


def audit_rows(rows, lengths, runs, warmup, steps, cfg):
    expected = [(n, WORKERS[(i+r)%len(WORKERS)], r, int(r<warmup))
                for n in lengths for r in range(warmup+runs) for i in range(len(WORKERS))]
    require(len(rows)==len(expected),'row count')
    cache = 4*cfg['n_layers']*cfg['d_model']*(2*cfg['context']+cfg['conv_width']-1)
    hashes = {}
    for row, key in zip(rows,expected):
        require(set(row)==set(FIELDS) and all(type(v) is int for v in row.values()),'row schema')
        require(tuple(row[k] for k in FIELDS[:4])==key,'row order or duplicate')
        n=row['prompt']
        require(row['prefill_ns']>0 and row['decode_ns']>0,'nonpositive timing')
        require(row['position']==n+steps and row['cache_bytes']==cache and row['logits_verified']==(steps+1)*cfg['vocab_size'],'state or comparison count')
        require(0<=row['output_fnv64']<2**64,'digest range')
        require(hashes.setdefault(n,row['output_fnv64'])==row['output_fnv64'],'output digest mismatch')
    result=[]
    for n in lengths:
        groups=[]
        for w in WORKERS:
            records=[r for r in rows if r['prompt']==n and r['workers']==w and not r['warmup']]
            pre=[r['prefill_ns']/1e6 for r in records]
            dec=[r['decode_ns']/1e6/steps for r in records]
            total=[a+b*steps for a,b in zip(pre,dec)]
            groups.append(dict(prompt=n,workers=w,runs=len(records),prefill_ms=stats(pre),decode_ms_per_token=stats(dec),
                               total_ms=stats(total),prefill_tokens_s=stats([1000*n/a for a in pre]),decode_tokens_s=stats([1000/a for a in dec])))
        for g in groups:
            for phase in ('prefill_ms','decode_ms_per_token','total_ms'):
                s=groups[0][phase]['median']/g[phase]['median']; m=groups[1][phase]['median']/g[phase]['median']
                g[phase]['speedup_vs_seq']=s
                g[phase]['speedup_vs_mt1']=m if g['workers'] else None
                g[phase]['efficiency_vs_mt1']=m/g['workers'] if g['workers'] else None
                g[phase]['efficiency_vs_seq']=s/g['workers'] if g['workers'] else None
        result.extend(groups)
    return result


def parse_csv(raw):
    reader=csv.DictReader(io.StringIO(raw)); require(tuple(reader.fieldnames or ())==FIELDS,'CSV schema')
    return [{k:int(v) for k,v in row.items()} for row in reader]


def metadata(build):
    cache={}
    for line in (build/'CMakeCache.txt').read_text(encoding='utf-8',errors='replace').splitlines():
        if '=' in line and not line.startswith(('//','#')):
            k,v=line.split('=',1); cache[k.split(':',1)[0]]=v
    require(cache.get('CMAKE_BUILD_TYPE')=='Release','build must be Release')
    compiler=cache.get('CMAKE_CXX_COMPILER');require(bool(compiler),'compiler missing')
    cpu=platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER','')
    if Path('/proc/cpuinfo').is_file():
        cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu)
    quota=Path('/sys/fs/cgroup/cpu.max')
    return dict(platform=platform.platform(),python=platform.python_version(),cpu=cpu,logical_cpus=os.cpu_count(),
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                cgroup_cpu_max=quota.read_text().strip() if quota.is_file() else None,
                cmake={k:cache.get(k) for k in ('CMAKE_BUILD_TYPE','CMAKE_GENERATOR','CMAKE_CXX_COMPILER','CMAKE_CXX_FLAGS','CMAKE_CXX_FLAGS_RELEASE','USE_CUDA','REQUIRE_COURSE_REFERENCE')},
                compiler_version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


def settings(smoke):
    return ('tiny_random',[1,8],2,1,4) if smoke else ('trained',[8,32,64,128,192],10,2,32)


def benchmark(artifacts,build,smoke):
    name,lengths,runs,warmup,steps=settings(smoke)
    hashes=inputs(artifacts); cfg=json.loads((artifacts/name/'config.json').read_text(encoding='utf-8'))
    # config.json is also frozen; assert directly against the original export pin.
    pin=json.loads((ROOT/'docs/evidence/F03_T03_validation.json').read_text(encoding='utf-8'))['artifact_members_sha256']
    key=f'{name}/config.json'; hashes[key]=file_sha(artifacts/key);require(hashes[key]==pin[key],'config hash')
    require(lengths[-1]+steps<=cfg['context'],'context budget')
    rng=random.Random(1337); ids=[rng.randrange(cfg['vocab_size']) for _ in range(lengths[-1]+steps)]
    exe=build/('data_cpu_benchmark.exe' if platform.system()=='Windows' else 'data_cpu_benchmark')
    exe_sha=file_sha(exe); sources={n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in BENCH_SOURCES}
    env=metadata(build)
    cmd=[str(exe),str(artifacts/name/'weights.bin'),str(runs),str(warmup),str(steps),','.join(map(str,lengths)),*map(str,ids)]
    print(f'Running {name}: {len(lengths)*len(WORKERS)*runs} measured + {len(lengths)*len(WORKERS)*warmup} warmup runs',flush=True)
    raw=subprocess.check_output(cmd,text=True)  # progress on inherited stderr
    rows=parse_csv(raw); summary=audit_rows(rows,lengths,runs,warmup,steps,cfg)
    require(file_sha(exe)==exe_sha and all(sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n'))==h for n,h in sources.items()),'executable/source changed')
    require(all(file_sha(artifacts/n)==h for n,h in hashes.items()),'artifact changed')
    return dict(schema_version=1,mode='smoke' if smoke else 'formal',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,model=name,config=cfg,
                seed=1337,token_ids=ids,lengths=lengths,workers=list(WORKERS),runs=runs,warmup=warmup,decode_steps=steps,precision='float32',
                schedule='length ascending; backend order rotates by round; one untimed reference per length',
                executable_sha256=exe_sha,source_sha256_lf=sources,artifact_sha256=hashes,rows=rows,summary=summary,
                measured_runs=len(lengths)*len(WORKERS)*runs,warmup_runs=len(lengths)*len(WORKERS)*warmup,
                logits_verified=sum(r['logits_verified'] for r in rows),max_abs_sequential=0.0)


def verify_report(report, artifacts, build):
    require(report['schema_version']==1 and report['mode'] in ('smoke','formal'),'report schema/mode')
    name,lengths,runs,warmup,steps=settings(report['mode']=='smoke')
    require((report['model'],report['lengths'],report['runs'],report['warmup'],report['decode_steps'])==(name,lengths,runs,warmup,steps),'experiment settings')
    require(report['workers']==list(WORKERS) and report['seed']==1337 and report['precision']=='float32','controls')
    hashes=inputs(artifacts); key=f'{name}/config.json'; hashes[key]=file_sha(artifacts/key)
    pin=json.loads((ROOT/'docs/evidence/F03_T03_validation.json').read_text(encoding='utf-8'))['artifact_members_sha256']
    require(hashes[key]==pin[key] and hashes==report['artifact_sha256'],'artifact hashes')
    cfg=json.loads((artifacts/key).read_text(encoding='utf-8'));require(cfg==report['config'],'config')
    rng=random.Random(1337); require(report['token_ids']==[rng.randrange(cfg['vocab_size']) for _ in range(lengths[-1]+steps)],'tokens')
    require(report['source_sha256_lf']=={n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in BENCH_SOURCES},'source hashes')
    exe=build/('data_cpu_benchmark.exe' if platform.system()=='Windows' else 'data_cpu_benchmark')
    require(file_sha(exe)==report['executable_sha256'],'executable hash')
    require(audit_rows(report['rows'],lengths,runs,warmup,steps,cfg)==report['summary'],'summary mismatch')
    require(report['measured_runs']==len(lengths)*len(WORKERS)*runs and report['warmup_runs']==len(lengths)*len(WORKERS)*warmup,'aggregate counts')
    require(report['logits_verified']==sum(r['logits_verified'] for r in report['rows']) and report['max_abs_sequential']==0,'aggregate correctness')
    print('PASS: source, executable, artifacts, schedule, all raw rows and recomputed summary')


def print_summary(report):
    print('N   backend  prefill ms   decode ms/token   prefill speedup   decode speedup')
    for g in report['summary']:
        a,b=g['prefill_ms'],g['decode_ms_per_token']
        label='seq' if not g['workers'] else f"MT-{g['workers']}"
        print(f"{g['prompt']:3} {label:>7} {a['median']:11.4f} {b['median']:17.4f} {a['speedup_vs_seq']:16.3f}x {b['speedup_vs_seq']:15.3f}x")
    print(f"PASS: {report['measured_runs']} measured + {report['warmup_runs']} warmup; {report['logits_verified']} logits bit-exact vs seq")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--smoke',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--verify-report',type=Path);a=p.parse_args()
    if a.verify_report:
        require(not a.out and not a.smoke,'verify-report cannot be combined with output or smoke')
        report=json.loads(a.verify_report.read_text(encoding='utf-8'));verify_report(report,a.artifacts.resolve(),a.build_dir.resolve());print_summary(report);return
    suffix='windows' if platform.system()=='Windows' else 'linux'
    path=a.out or ROOT/'docs/evidence'/f"F05_T03_cpu_{'smoke' if a.smoke else 'benchmark'}_{suffix}.json"
    require(not path.exists(),f'refusing overwrite: {path}')
    report=benchmark(a.artifacts.resolve(),a.build_dir.resolve(),a.smoke)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print_summary(report); print(f'Report: {path}')

if __name__=='__main__':main()
