"""Controlled batch-1 KV-cache/recomputation benchmark. All outputs are host-ready FP32."""
import argparse
import datetime
import json
import math
import platform
import random
import struct
import subprocess
from pathlib import Path
from benchmark_cpu_inference import metadata, stats
from benchmark_cuda_opt_inference import FIELDS, parse_csv, digest, compare_capture
from verify_generation import ROOT, ARTIFACTS, inputs, PIN, sha, file_sha, require

LABELS=('CPU-seq/cache','CPU-seq/recompute','CPU-MT2/cache','CPU-MT2/recompute','CUDA-naive/cache','CUDA-naive/recompute','CUDA-opt/cache','CUDA-opt/recompute')
ADDITIONS=('src/inference/kv_cache_benchmark.cpp','scripts/benchmark_kv_cache.py','tests/unit/test_kv_cache_benchmark.py')
TIMING='steady_clock; host-ready last-row logits; prefill then forced decode; D2H and synchronization included; cache/workspace prepared outside timer; stateless temporary allocations included; weights, pool, sampling, tokenization, validation excluded'


def sources():
    old=json.loads((ROOT/'docs/evidence/F08_T02_validation.json').read_text(encoding='utf-8'))['bundle_members_sha256']
    names=[n for n in old if n.startswith(('src/','include/','scripts/','tests/','configs/')) or n=='CMakeLists.txt']
    return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in sorted(set(names)|set(ADDITIONS))}


def controls(artifacts,mode,cuda):
    require(mode in ('smoke','formal','greedy'),'mode')
    name='tiny_random' if mode=='smoke' else 'trained'
    lens,runs,warm,steps=([1,8],2,1,4) if mode=='smoke' else ([8,32,64,128,192],10,2,15) if mode=='formal' else ([8],1,1,49)
    hashes=inputs(artifacts);key=f'{name}/config.json';hashes[key]=file_sha(artifacts/key)
    require(hashes[key]==json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256'][key],'config hash')
    cfg=json.loads((artifacts/key).read_text(encoding='utf-8'))
    require(lens[-1]+steps<=cfg['context'],'context budget')
    rng=random.Random(1337);ids=[rng.randrange(cfg['vocab_size']) for _ in range(lens[-1]+steps)]
    greedy=None
    if mode=='greedy':
        g=json.loads((artifacts/'trained/generation.json').read_text(encoding='utf-8'));greedy=g['generated_ids'];ids=g['prompt_ids']+greedy[:-1]
        require(len(greedy)==50 and len(ids)==57,'frozen greedy size')
    return dict(mode=mode,model=name,config=cfg,seed=1337,token_ids=ids,expected_greedy=greedy,lengths=lens,runs=runs,warmup=warm,decode_steps=steps,backends=list(LABELS[:8 if cuda else 4]),precision='float32',timing=TIMING,artifact_sha256=hashes)


def audit_rows(rows,capture,c):
    lens,runs,warm,steps,cfg,labels=(c[k] for k in ('lengths','runs','warmup','decode_steps','config','backends'))
    variants=len(labels);require(variants in (4,8) and labels==list(LABELS[:variants]),'backend set')
    expected=[(n,(i+r)%variants,r,int(r<warm)) for n in lens for r in range(runs+warm) for i in range(variants)]
    require(len(rows)==len(expected),'row count')
    vocab=cfg['vocab_size'];count=(steps+1)*vocab;size=count*4
    cache=4*cfg['n_layers']*cfg['d_model']*(2*cfg['context']+cfg['conv_width']-1)
    require(len(capture)==len(lens)*variants*size,'capture size')
    signatures={};pairs={}
    for idx,n in enumerate(lens):
        traces=[capture[(idx*variants+k)*size:(idx*variants+k+1)*size] for k in range(variants)]
        for k,raw in enumerate(traces):
            e,f=compare_capture(raw,traces[0],vocab);signatures[n,k]=(digest(raw),e,f)
            if c.get('expected_greedy') is not None:
                a=struct.unpack(f'<{count}f',raw)
                require([max(range(vocab),key=lambda j:a[i+j]) for i in range(0,count,vocab)]==c['expected_greedy'],'frozen greedy mismatch')
        for k in range(0,variants,2):pairs[n,k]=compare_capture(traces[k+1],traces[k],vocab)
    for row,key in zip(rows,expected):
        require(set(row)==set(FIELDS) and all(type(row[k]) is int for k in FIELDS[:-2]),'row schema')
        require(tuple(row[k] for k in FIELDS[:4])==key,'row schedule')
        n,k,_,_=key
        require(row['prefill_ns']>0 and row['decode_ns']>0,'timing')
        require(row['position']==n+steps and row['cache_bytes']==(0 if k%2 else cache) and row['logits_verified']==count,'state/count')
        h,e,f=signatures[n,k]
        require(row['output_fnv64']==h and math.isclose(row['max_abs'],e,rel_tol=1e-13,abs_tol=0) and math.isclose(row['max_tolerance_fraction'],f,rel_tol=1e-13,abs_tol=0),'capture/digest/metrics mismatch')
    result=[]
    for n in lens:
        groups=[]
        for k,label in enumerate(labels):
            rec=[r for r in rows if r['prompt']==n and r['backend']==k and not r['warmup']]
            pre=[r['prefill_ns']/1e6 for r in rec];dec=[r['decode_ns']/1e6/steps for r in rec]
            positions=n+steps if k%2==0 else (steps+1)*n+steps*(steps+1)//2
            groups.append(dict(prompt=n,backend=label,runs=len(rec),cache_bytes=0 if k%2 else cache,processed_positions=positions,prefill_ms=stats(pre),decode_ms_per_token=stats(dec),total_ms=stats([a+b*steps for a,b in zip(pre,dec)]),decode_tokens_s=stats([1000/a for a in dec])))
        for k in range(0,variants,2):
            a,b=groups[k:k+2];e,f=pairs[n,k]
            a['speedup_vs_recompute']={phase:b[phase]['median']/a[phase]['median'] for phase in ('prefill_ms','decode_ms_per_token','total_ms')}
            a['positions_ratio']=b['processed_positions']/a['processed_positions'];a['pair_max_abs']=e;a['pair_max_tolerance_fraction']=f
        result.extend(groups)
    return result


def exe_path(build):return build/('data_kv_cache_benchmark.exe' if platform.system()=='Windows' else 'data_kv_cache_benchmark')


def audit(report,capture,artifacts,build=None):
    require(report['task']=='F08-T03' and report['schema_version']==1,'identity')
    cuda=len(report['backends'])==8;c=controls(artifacts,report['mode'],cuda)
    require(all(report[k]==v for k,v in c.items()),'controls')
    require(report['source_sha256_lf']==sources() and report['capture_sha256']==sha(capture),'source/capture hash')
    if build is not None:require(file_sha(exe_path(build))==report['executable_sha256'],'executable hash')
    require(audit_rows(report['rows'],capture,c)==report['summary'],'summary mismatch')
    m=len(c['lengths'])*len(c['backends']);rows=report['rows']
    require(report['measured_runs']==m*c['runs'] and report['warmup_runs']==m*c['warmup'],'aggregate counts')
    require(report['logits_verified']==sum(r['logits_verified'] for r in rows) and report['max_abs_sequential']==max(r['max_abs'] for r in rows),'aggregate error')
    require(report['environment']['cmake']['USE_CUDA']==('ON' if cuda else 'OFF') and report['environment']['cmake']['CMAKE_BUILD_TYPE']=='Release','build controls')
    print('PASS: raw schedule, FP32 captures, paired cache/recompute logits, digests, argmax and statistics',flush=True)


def run(artifacts,build,mode,capture_path):
    env=metadata(build);c=controls(artifacts,mode,env['cmake']['USE_CUDA']=='ON');exe=exe_path(build);h=file_sha(exe);src=sources()
    cmd=[str(exe),str(artifacts/c['model']/'weights.bin'),str(c['runs']),str(c['warmup']),str(c['decode_steps']),','.join(map(str,c['lengths'])),str(capture_path),*map(str,c['token_ids'])]
    rows=parse_csv(subprocess.check_output(cmd,text=True));cap=capture_path.read_bytes();summary=audit_rows(rows,cap,c)
    m=len(c['lengths'])*len(c['backends']);report=dict(schema_version=1,task='F08-T03',**c,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,executable_sha256=h,source_sha256_lf=src,capture_sha256=sha(cap),rows=rows,summary=summary,measured_runs=m*c['runs'],warmup_runs=m*c['warmup'],logits_verified=sum(r['logits_verified'] for r in rows),max_abs_sequential=max(r['max_abs'] for r in rows))
    audit(report,cap,artifacts,build);return report


def print_summary(r):
    print('N  backend  prefill ms  decode ms/token  total ms  decode cache speedup')
    for g in r['summary']:
        speed=g.get('speedup_vs_recompute',{}).get('decode_ms_per_token')
        print(f"{g['prompt']:3} {g['backend']:>22} {g['prefill_ms']['median']:10.4f} {g['decode_ms_per_token']['median']:10.4f} {g['total_ms']['median']:10.4f} {str(round(speed,4))+'x' if speed is not None else '-'}")
    print(f"PASS: {r['mode']}: {r['measured_runs']} measured + {r['warmup_runs']} warmup; {r['logits_verified']} runner-checked logits; max abs={r['max_abs_sequential']:.9g}")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--mode',choices=['smoke','formal','greedy'],default='smoke');p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args()
    if a.verify_report:
        require(not a.out,'verify options');r=json.loads(a.verify_report.read_text(encoding='utf-8'));audit(r,a.capture.read_bytes(),a.artifacts.resolve(),a.build_dir.resolve())
    else:
        require(a.out is not None and a.out.resolve()!=a.capture.resolve() and not a.out.exists() and not a.capture.exists(),'new output and capture required');a.out.parent.mkdir(parents=True,exist_ok=True);a.capture.parent.mkdir(parents=True,exist_ok=True)
        r=run(a.artifacts.resolve(),a.build_dir.resolve(),a.mode,a.capture.resolve());a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print_summary(r)
if __name__=='__main__':main()
