"""Audit controlled FP32 norm/attention microbenchmarks, including every captured output."""
import argparse
import csv
import io
import json
import math
import platform
import struct
import subprocess
from pathlib import Path
from verify_cuda_norm_attention_opt import ROOT, ARTIFACTS, SOURCES, frozen, require, sha, file_sha
from benchmark_cpu_inference import stats
from benchmark_cuda_inference import digest
from benchmark_cuda_linear import BENCH_SOURCES as BENCH_GPU_SOURCES

OPS=(('norm',256,256),('softmax',256,256),('attention_full',768,256),('attention_window128',768,256))
LENGTHS=(1,8,64,192,512)
FIELDS=('operation','prompt','in','out','algorithm','round','warmup','ns','values','max_abs','max_fraction','output_fnv64')
BENCH_SOURCES=tuple(dict.fromkeys(BENCH_GPU_SOURCES+SOURCES+('src/inference/cuda_norm_attention_benchmark.cpp','scripts/benchmark_cuda_norm_attention.py','tests/unit/test_cuda_norm_attention_benchmark.py')))
TIMING='steady_clock; norm/attention output allocation + wrapper + device sync included; softmax in-place with reset outside timer; weights/input upload, output download and validation excluded; not kernel-only'

def algorithms(n):return ('naive','opt')
def parse_csv(text):
    r=csv.DictReader(io.StringIO(text));require(tuple(r.fieldnames or ())==FIELDS,'CSV schema')
    return [{k:(v if k in ('operation','algorithm') else float(v) if k in ('max_abs','max_fraction') else int(v)) for k,v in row.items()} for row in r]

def audit(rows,capture,ops=OPS,lengths=LENGTHS,runs=10,warm=2):
    cursor=offset=0;summary=[];checked=0
    for name,inc,out in ops:
        for n in lengths:
            algs=algorithms(n);count=n*out;size=4*count;refs={};group={a:[] for a in algs}
            for a in algs:
                raw=capture[offset:offset+size];offset+=size
                require(len(raw)==size,'truncated capture')
                values=struct.unpack(f'<{count}f',raw);require(all(map(math.isfinite,values)),'nonfinite capture')
                refs[a]=(values,digest(raw))
            reference=refs['naive'][0];metrics={}
            for a,(values,h) in refs.items():
                errors=[abs(x-y) for x,y in zip(values,reference)]
                ma=max(errors);mf=max(e/(.001+.0001*abs(y)) for e,y in zip(errors,reference));require(mf<=1,'numerical tolerance')
                metrics[a]=(ma,mf,h)
            for r in range(runs+warm):
                for k in range(len(algs)):
                    a=algs[(k+r)%len(algs)];require(cursor<len(rows),'missing row');v=rows[cursor];cursor+=1
                    require(tuple(v[x] for x in FIELDS[:7])==(name,n,inc,out,a,r,int(r<warm)),'schedule mismatch')
                    require(type(v['ns']) is int and v['ns']>0 and v['values']==count,'invalid timing/count')
                    ma,mf,h=metrics[a];require(v['output_fnv64']==h and v['max_abs']==ma and math.isclose(v['max_fraction'],mf,rel_tol=1e-14,abs_tol=1e-15),'capture metric or digest mismatch')
                    checked+=count
                    if r>=warm:group[a].append(v['ns']/1e6)
            baseline=stats(group['naive'])['median']
            for a in algs:
                s=stats(group[a]);summary.append({'operation':name,'prompt':n,'in':inc,'out':out,'algorithm':a,'latency_ms':s,'speedup_vs_naive':baseline/s['median'],'max_abs':metrics[a][0],'max_fraction':metrics[a][1]})
    require(cursor==len(rows) and offset==len(capture),'extra rows or capture bytes')
    return {'summary':summary,'rows':cursor,'measured':len(summary)*runs,'warmup':len(summary)*warm,'values_checked':checked,'captured_values':offset//4,'max_abs':max(x['max_abs'] for x in summary),'max_fraction':max(x['max_fraction'] for x in summary)}

def pins(artifacts,build):
    f=frozen(artifacts);exe=build/('data_cuda_norm_attention_benchmark.exe' if platform.system()=='Windows' else 'data_cuda_norm_attention_benchmark')
    return exe,{'schema_version':1,'timing':TIMING,'platform':platform.platform(),'weights_sha256':f['weights_sha256']['trained'],'executable_sha256':file_sha(exe),'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in BENCH_SOURCES}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build-cuda');p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args()
    require(bool(a.out)!=bool(a.verify_report),'choose --out or --verify-report');exe,meta=pins(a.artifacts,a.build_dir)
    if a.verify_report:
        report=json.loads(a.verify_report.read_text(encoding='utf-8'));require(all(report[k]==v for k,v in meta.items()),'metadata mismatch');rows=report['raw_rows'];raw=a.capture.read_bytes();require(report['capture_sha256']==sha(raw),'capture hash');require(report['results']==audit(rows,raw),'summary mismatch')
    else:
        require(not a.out.exists() and not a.capture.exists() and a.out.resolve()!=a.capture.resolve(),'output already exists or paths collide');a.capture.parent.mkdir(parents=True,exist_ok=True);a.out.parent.mkdir(parents=True,exist_ok=True)
        result=subprocess.run([str(exe),str(a.artifacts/'trained/weights.bin'),str(a.capture)],capture_output=True,text=True,check=True,timeout=600)
        rows=parse_csv(result.stdout);raw=a.capture.read_bytes();report={**meta,'capture_sha256':sha(raw),'raw_rows':rows,'results':audit(rows,raw)}
        with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    for s in report['results']['summary']:print(f"{s['operation']:10s} N={s['prompt']:3d} {s['algorithm']:7s} {s['latency_ms']['median']:.6f} ms {s['speedup_vs_naive']:.3f}x")
    r=report['results'];print(f"PASS: {r['measured']} measured + {r['warmup']} warmup, {r['values_checked']} values checked, {r['captured_values']} captured FP32 values; max abs {r['max_abs']:.9g}")
if __name__=='__main__':main()
