"""Verify sequential C++ kernels against frozen FP32 PyTorch fixtures (stdlib only)."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require, sha

FIXTURE=ROOT/'tests/fixtures/cpu_ops_reference.json'
FIXTURE_SHA256='6851b7602dad3114a365d432e70ab9e510bab7c805c8001b7becfb379f973e07'  # canonical LF bytes
SOURCES=('CMakeLists.txt','include/data/config.hpp','src/core/config.cpp','include/data/weights.hpp',
         'src/inference/weights.cpp','include/data/cpu_ops.hpp','src/inference/cpu_ops.cpp',
         'src/inference/cpu_ops_probe.cpp','tests/unit/test_cpu_ops.cpp','scripts/generate_cpu_ops_reference.py','scripts/verify_cpu_ops.py')
STAGES=('embedding','ln1','conv','residual1','ln2','qkv','attention','projection','residual2','ln3','fc1','gelu','fc2','residual3','diagnostic_final_norm','diagnostic_tied_projection')


def compare(actual, expected, atol, rtol):
    require(actual['shape']==expected['shape'],'shape mismatch')
    x,y=actual['values'],expected['values']
    require(len(x)==len(y)==math.prod(expected['shape']) and len(y)>0,'length mismatch')
    max_abs=0.;max_scaled=0.;sq=0.
    for a,b in zip(x,y):
        require(math.isfinite(a) and math.isfinite(b),'nonfinite value')
        err=abs(a-b);limit=atol+rtol*abs(b)
        require(err<=limit,f'tolerance exceeded: actual {a}, expected {b}, abs {err}, limit {limit}')
        max_abs=max(max_abs,err);max_scaled=max(max_scaled,err/limit);sq+=err*err
    return {'values':len(y),'max_abs':max_abs,'rmse':math.sqrt(sq/len(y)),'max_tolerance_fraction':max_scaled}


def verify(artifacts,exe):
    pins=json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    fixture_bytes=FIXTURE.read_bytes().replace(b'\r\n',b'\n')
    require(sha(fixture_bytes)==FIXTURE_SHA256,'frozen fixture hash mismatch')
    ref=json.loads(fixture_bytes)
    require(ref['atol']==1e-3 and ref['rtol']==1e-4,'tolerance drift')
    require(file_sha(artifacts/'manifest.json')==ref['input_manifest_sha256']==pins['manifest.json'],'manifest mismatch')
    require(len(ref['cases'])==6 and set(ref['weights_sha256'])=={'trained','tiny_random','tiny_window8'},'fixture cases')
    for n,h in ref['weights_sha256'].items():
        require(file_sha(artifacts/n/'weights.bin')==h==pins[f'{n}/weights.bin'],f'{n} weights hash')
    results=[]
    for case in ref['cases']:
        n=case['model'];ids=case['tokens']
        p=subprocess.run([str(exe),str(artifacts/n/'weights.bin'),*map(str,ids)],capture_output=True,text=True,check=True)
        actual=json.loads(p.stdout);expected=case['stages']
        require(set(actual)==set(expected)==set(STAGES),'stage set mismatch')
        stats={}
        for stage in STAGES:
            try:stats[stage]=compare(actual[stage],expected[stage],ref['atol'],ref['rtol'])
            except ValueError as e:raise ValueError(f'{n} N={len(ids)} {stage}: {e}') from e
        mx=max(v['max_abs'] for v in stats.values())
        results.append({'model':n,'tokens':ids,'stages':stats,'max_abs':mx})
        print(f'PASS: {n} N={len(ids)}: {len(stats)} stages, max abs={mx:.9g}')
    return {'schema_version':1,'platform':platform.platform(),'python':platform.python_version(),
            'executable_sha256':file_sha(exe),'fixture_sha256':sha(fixture_bytes),'input_manifest_sha256':pins['manifest.json'],
            'weights_sha256':ref['weights_sha256'],'atol':ref['atol'],'rtol':ref['rtol'],
            'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
            'cases':results,'stages_verified':sum(len(r['stages']) for r in results),
            'values_verified':sum(s['values'] for r in results for s in r['stages'].values()),
            'max_abs':max(r['max_abs'] for r in results)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F04_T02_ops_windows.json');a=p.parse_args()
    require(not a.out.exists(),'report already exists');exe=a.build_dir/('data_cpu_ops_probe.exe' if platform.system()=='Windows' else 'data_cpu_ops_probe')
    report=verify(a.artifacts.resolve(),exe.resolve());a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {report["stages_verified"]} stages, {report["values_verified"]} values; report: {a.out}')

if __name__=='__main__':main()
