"""Same-host CPU/CUDA inference benchmark; audit all timing rows and representative FP32 traces."""
import argparse
import csv
import datetime
import io
import json
import math
import random
import struct
import subprocess
from pathlib import Path
from benchmark_cpu_inference import BENCH_SOURCES, metadata, settings, stats
from verify_cuda_transformer_opt import ROOT, ARTIFACTS, SOURCES, frozen, file_sha, sha, require
from verify_cpu_transformer import PIN

BACKENDS=('seq','MT-1','MT-2','CUDA-naive','CUDA-opt')
FIELDS=('prompt','backend','round','warmup','prefill_ns','decode_ns','position','cache_bytes','logits_verified','output_fnv64','max_abs','max_tolerance_fraction')
OPT_BENCH_SOURCES=tuple(dict.fromkeys(BENCH_SOURCES+SOURCES+('src/inference/cuda_benchmark.cpp','scripts/benchmark_cuda_inference.py','tests/unit/test_cuda_benchmark.py','src/inference/cuda_opt_benchmark.cpp','scripts/benchmark_cuda_opt_inference.py','tests/unit/test_cuda_opt_benchmark.py','src/inference/cuda_opt_profile.cpp','scripts/audit_cuda_opt_profile.py','tests/unit/test_cuda_opt_profile.py')))
TIMING='host-ready logits; steady_clock; CUDA D2H and synchronization included; optimized workspace prepared per length; weights/pool/cache setup, validation, sampling and tokenization excluded'
SCHEDULE='length ascending; backend order rotates by round; one untallied sequential reference per length'

def parse_csv(raw):
    reader=csv.DictReader(io.StringIO(raw));require(tuple(reader.fieldnames or ())==FIELDS,'CSV schema')
    return [{k:(float(v) if k in FIELDS[-2:] else int(v)) for k,v in row.items()} for row in reader]

def digest(raw):
    h=14695981039346656037
    for b in raw:h=((h^b)*1099511628211)&0xffffffffffffffff
    return h

def compare_capture(raw,ref,vocab):
    require(len(raw)==len(ref) and len(raw)% (4*vocab)==0,'capture shape')
    a=struct.unpack(f'<{len(raw)//4}f',raw);b=struct.unpack(f'<{len(ref)//4}f',ref)
    require(all(map(math.isfinite,a)) and all(map(math.isfinite,b)),'nonfinite capture')
    error=[abs(x-y) for x,y in zip(a,b)]
    fraction=max(e/(.001+.0001*abs(y)) for e,y in zip(error,b))
    require(fraction<=1,'capture tolerance')
    for i in range(0,len(a),vocab):
        require(max(range(vocab),key=lambda j:a[i+j])==max(range(vocab),key=lambda j:b[i+j]),'capture argmax')
    return max(error),fraction

def audit_rows(rows,capture,lengths,runs,warm,steps,cfg):
    expected=[(n,(i+r)%5,r,int(r<warm)) for n in lengths for r in range(warm+runs) for i in range(5)]
    require(len(rows)==len(expected),'row count')
    vocab=cfg['vocab_size'];count=(steps+1)*vocab;size=4*count
    require(len(capture)==len(lengths)*5*size,'capture size')
    cache=4*cfg['n_layers']*cfg['d_model']*(2*cfg['context']+cfg['conv_width']-1)
    signatures={}
    for idx,n in enumerate(lengths):
        ref=capture[idx*5*size:(idx*5+1)*size]
        for k in range(5):
            v=capture[(idx*5+k)*size:(idx*5+k+1)*size]
            require(k>=3 or v==ref,'CPU bit-exact capture')
            e,f=compare_capture(v,ref,vocab);signatures[n,k]=(digest(v),e,f)
    for row,key in zip(rows,expected):
        require(set(row)==set(FIELDS) and all(type(row[k]) is int for k in FIELDS[:-2]),'row schema')
        require(tuple(row[k] for k in FIELDS[:4])==key,'row schedule')
        n,k,_,_=key
        require(row['prefill_ns']>0 and row['decode_ns']>0,'timing')
        require(row['position']==n+steps and row['cache_bytes']==cache and row['logits_verified']==count,'state/count')
        h,e,f=signatures[n,k]
        require(row['output_fnv64']==h and math.isclose(row['max_abs'],e,rel_tol=1e-13,abs_tol=0) and math.isclose(row['max_tolerance_fraction'],f,rel_tol=1e-13,abs_tol=0),'capture/digest/metrics mismatch')
    result=[]
    for n in lengths:
        groups=[]
        for k,label in enumerate(BACKENDS):
            rec=[r for r in rows if r['prompt']==n and r['backend']==k and not r['warmup']]
            pre=[r['prefill_ns']/1e6 for r in rec];dec=[r['decode_ns']/1e6/steps for r in rec]
            groups.append(dict(prompt=n,backend=label,runs=len(rec),prefill_ms=stats(pre),decode_ms_per_token=stats(dec),total_ms=stats([a+b*steps for a,b in zip(pre,dec)]),prefill_tokens_s=stats([1000*n/a for a in pre]),decode_tokens_s=stats([1000/a for a in dec])))
        for g in groups:
            for phase in ('prefill_ms','decode_ms_per_token','total_ms'):
                g[phase]['speedup_vs_seq']=groups[0][phase]['median']/g[phase]['median']
                g[phase]['speedup_vs_mt2']=groups[2][phase]['median']/g[phase]['median']
                g[phase]['speedup_vs_naive']=groups[3][phase]['median']/g[phase]['median']
        result.extend(groups)
    return result

def controls(artifacts,smoke):
    name,lens,runs,warm,steps=settings(smoke);hashes=frozen(artifacts);key=f'{name}/config.json'
    hashes[key]=file_sha(artifacts/key);require(hashes[key]==json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256'][key],'config hash')
    cfg=json.loads((artifacts/key).read_text(encoding='utf-8'));rng=random.Random(1337);ids=[rng.randrange(cfg['vocab_size']) for _ in range(lens[-1]+steps)]
    return dict(mode='smoke' if smoke else 'formal',model=name,config=cfg,seed=1337,token_ids=ids,lengths=lens,runs=runs,warmup=warm,decode_steps=steps,backends=list(BACKENDS),precision='float32',timing=TIMING,schedule=SCHEDULE,artifact_sha256=hashes)

def sources():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in OPT_BENCH_SOURCES}

def audit(report,capture,artifacts,build=None):
    require(report['schema_version']==1 and report['mode'] in ('smoke','formal'),'schema/mode')
    c=controls(artifacts,report['mode']=='smoke');require(all(report[k]==v for k,v in c.items()),'controls')
    require(report['source_sha256_lf']==sources(),'source hashes')
    require(sha(capture)==report['capture_sha256'],'capture SHA')
    if build is not None:require(file_sha(build/'data_cuda_opt_benchmark')==report['executable_sha256'],'executable hash')
    require(audit_rows(report['rows'],capture,c['lengths'],c['runs'],c['warmup'],c['decode_steps'],c['config'])==report['summary'],'summary mismatch')
    require(report['measured_runs']==len(c['lengths'])*5*c['runs'] and report['warmup_runs']==len(c['lengths'])*5*c['warmup'],'aggregate counts')
    require(report['logits_verified']==sum(r['logits_verified'] for r in report['rows']) and report['max_abs_sequential']==max(r['max_abs'] for r in report['rows']) and report['max_tolerance_fraction']==max(r['max_tolerance_fraction'] for r in report['rows']),'aggregate errors')
    env=report['environment'];require(env['cmake']['CMAKE_BUILD_TYPE']=='Release' and env['cmake']['USE_CUDA']=='ON','build controls')
    print('PASS: sources, frozen inputs, raw schedule, captured FP32 traces, repeated digests and recomputed statistics',flush=True)

def run(artifacts,build,smoke,capture_path):
    c=controls(artifacts,smoke);env=metadata(build);require(env['cmake']['USE_CUDA']=='ON','CUDA build required')
    exe=build/'data_cuda_opt_benchmark';h=file_sha(exe);src=sources()
    cmd=[str(exe),str(artifacts/c['model']/'weights.bin'),str(c['runs']),str(c['warmup']),str(c['decode_steps']),','.join(map(str,c['lengths'])),str(capture_path),*map(str,c['token_ids'])]
    rows=parse_csv(subprocess.check_output(cmd,text=True));cap=capture_path.read_bytes()
    summary=audit_rows(rows,cap,c['lengths'],c['runs'],c['warmup'],c['decode_steps'],c['config'])
    report=dict(schema_version=1,**c,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,executable_sha256=h,source_sha256_lf=src,capture_sha256=sha(cap),rows=rows,summary=summary,measured_runs=len(c['lengths'])*5*c['runs'],warmup_runs=len(c['lengths'])*5*c['warmup'],logits_verified=sum(r['logits_verified'] for r in rows),max_abs_sequential=max(r['max_abs'] for r in rows),max_tolerance_fraction=max(r['max_tolerance_fraction'] for r in rows))
    audit(report,cap,artifacts,build);return report

def print_summary(r):
    print('N   backend     prefill ms   decode ms/token   prefill vs seq   decode vs seq   prefill vs naive   decode vs naive')
    for g in r['summary']:
        a,b=g['prefill_ms'],g['decode_ms_per_token'];print(f"{g['prompt']:3} {g['backend']:>11} {a['median']:11.4f} {b['median']:17.4f} {a['speedup_vs_seq']:16.3f}x {b['speedup_vs_seq']:15.3f}x {a['speedup_vs_naive']:17.3f}x {b['speedup_vs_naive']:16.3f}x")
    print(f"PASS: {r['measured_runs']} measured + {r['warmup_runs']} warmup; {r['logits_verified']} logits within tolerance, all argmax match; max abs={r['max_abs_sequential']:.9g}")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build-cuda');p.add_argument('--smoke',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args()
    if a.verify_report:
        require(not a.out and not a.smoke,'verify options');r=json.loads(a.verify_report.read_text(encoding='utf-8'));audit(r,a.capture.read_bytes(),a.artifacts.resolve(),a.build_dir.resolve())
    else:
        require(a.out is not None and a.out.resolve()!=a.capture.resolve() and not a.out.exists() and not a.capture.exists(),'new output and capture required')
        a.out.parent.mkdir(parents=True,exist_ok=True);a.capture.parent.mkdir(parents=True,exist_ok=True)
        r=run(a.artifacts.resolve(),a.build_dir.resolve(),a.smoke,a.capture.resolve());a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print_summary(r)
if __name__=='__main__':main()
