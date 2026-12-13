"""Independent stdlib reference for request-local host sampling; frozen F03 logits."""
import argparse
import hashlib
import json
import math
import platform
import struct
import subprocess
from pathlib import Path
from verify_cpu_transformer import ROOT, ARTIFACTS, MODELS, inputs, require, file_sha

MODES = ((0.,0,1.), (.5,0,1.), (1.,0,1.), (2.,0,1.), (1.,20,1.), (.8,40,.9), (1.,0,.9))
MASK=(1<<64)-1
SOURCES=('CMakeLists.txt','include/data/sampling.hpp','src/inference/sampling.cpp','src/inference/sampling_probe.cpp','tests/unit/test_sampling.cpp','scripts/verify_sampling.py','tests/unit/test_sampling_reference.py')

def fp32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]

def probabilities(xs, temperature, k, p):
    xs=list(map(fp32,xs))
    order=sorted(range(len(xs)),key=lambda i:(-xs[i],i))
    if temperature==0:return [(order[0],1.)]
    if k:order=order[:k]
    weights=[(i,math.exp((xs[i]-xs[order[0]])/temperature)) for i in order]
    weights=[(i,w) for i,w in weights if w>0]
    total=sum(w for _,w in weights)
    if p<1:
        prefix=[]; mass=0.
        for i,w in weights:
            prefix.append((i,w));mass+=w
            if mass>=p*total:break
        weights,total=prefix,mass
    return [(i,w/total) for i,w in weights if w/total>0]

def uniforms(seed,count):
    for _ in range(count):
        seed=(seed+0x9e3779b97f4a7c15)&MASK
        z=seed
        z=((z^(z>>30))*0xbf58476d1ce4e5b9)&MASK
        z=((z^(z>>27))*0x94d049bb133111eb)&MASK
        yield ((z^(z>>31))>>11)/2**53

def select(d,u):
    target=u*sum(p for _,p in d); cumulative=0.
    for i,p in d:
        cumulative+=p
        if target<cumulative:return i
    return d[-1][0]

def run(exe,xs,mode,seed,count):
    p=subprocess.run([str(exe),*map(str,mode),str(seed),str(count)],input=' '.join(map(str,xs)),capture_output=True,text=True,check=True)
    return json.loads(p.stdout)

def vectors(root):
    for name in MODELS:
        d=json.loads((root/name/'reference.json').read_text(encoding='utf-8'))
        for i,e in enumerate(d['entries']):yield name,f'official-{i}',e['last_logits']
        d=json.loads((root/name/'incremental_reference.json').read_text(encoding='utf-8'))
        for i,e in enumerate(d['cases']):
            yield name,f'prefill-{i}',e['prefill_logits']
            for j,v in enumerate(e['decode']):yield name,f'decode-{i}-{j}',v['logits']

def verify(artifacts,build):
    pins=inputs(artifacts)
    exe=build/('data_sampling_probe.exe' if platform.system()=='Windows' else 'data_sampling_probe')
    rows=[];seed=1337;count=16
    for model,case,xs in vectors(artifacts):
        for mode in MODES:
            expected=probabilities(xs,*mode); actual=run(exe,xs,mode,seed,count)
            require(set(actual)=={'candidates','samples'},'probe schema')
            got=actual['candidates']
            require([i for i,_ in got]==[i for i,_ in expected],f'candidate IDs {model} {case} {mode}')
            require(all(math.isfinite(p) and p>0 for _,p in got) and abs(sum(p for _,p in got)-1)<1e-12,'normalization')
            err=max(abs(p-q) for (_,p),(_,q) in zip(got,expected))
            require(err<1e-12,'probability error')
            ids=[expected[0][0]]*count if mode[0]==0 else [select(expected,u) for u in uniforms(seed,count)]
            require(actual['samples']==ids,'sample mismatch')
            rows.append(dict(model=model,case=case,temperature=mode[0],top_k=mode[1],top_p=mode[2],candidate_count=len(got),max_abs=err,samples=actual['samples']))
    require(len(rows)==64*len(MODES),'vector count')
    invalid=[(('1','0','1','0','1'),''),(('1','0','1','0','1'),'1 nan'),(('1','0','1','0','1'),'1 1e100'),(('1','0','1','0','1'),'1 1oops'),(('-1','0','1','0','1'),'1 2'),(('1','3','1','0','1'),'1 2'),(('1','0','0','0','1'),'1 2'),(('1','0','1.01','0','1'),'1 2'),(('1','-1','1','0','1'),'1 2'),(('1','0','1','-1','1'),'1 2'),(('1','0','1','0','-1'),'1 2')]
    for args,text in invalid:
        r=subprocess.run([str(exe),*args],input=text,text=True,capture_output=True)
        require(r.returncode!=0 and not r.stdout.strip(),'invalid CLI accepted')
    return dict(schema_version=1,task='F08-T01',platform=platform.platform(),python=platform.python_version(),seed=seed,samples_per_case=count,source_sha256_lf={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in SOURCES},artifact_sha256=pins,executable_sha256=file_sha(exe),vectors=64,configurations=len(rows),probabilities_verified=sum(r['candidate_count'] for r in rows),samples_verified=len(rows)*count,invalid_cli_rejected=len(invalid),max_abs=max(r['max_abs'] for r in rows),rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'report exists; choose a new output path')
    r=verify(a.artifacts.resolve(),a.build_dir.resolve());a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {r["vectors"]} vectors, {r["configurations"]} configurations, {r["probabilities_verified"]} probabilities, {r["samples_verified"]} sampled IDs, {r["invalid_cli_rejected"]} invalid CLI cases; max abs={r["max_abs"]:.9g}; report: {a.out}')
if __name__=='__main__':main()
