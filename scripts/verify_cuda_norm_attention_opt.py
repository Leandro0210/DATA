"""Verify optimized normalization and attention in a full first-block diagnostic against naive CUDA, CPU and frozen PyTorch."""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require, sha
from verify_cpu_ops import FIXTURE, FIXTURE_SHA256, STAGES, compare

GPU_STAGES=STAGES
SOURCES=('CMakeLists.txt','include/data/config.hpp','src/core/config.cpp','include/data/weights.hpp',
         'src/inference/weights.cpp','include/data/cpu_ops.hpp','src/inference/cpu_ops.cpp',
         'src/inference/cpu_ops_probe.cpp','scripts/verify_cpu_ops.py','scripts/verify_tllm_loader.py',
         'include/data/cuda_ops.hpp','src/inference/cuda_ops.cu','src/inference/cuda_ops_probe.cpp',
         'tests/cuda/test_cuda_ops.cpp','scripts/verify_cuda_ops.py','include/data/cuda_attention.hpp',
         'src/inference/cuda_attention.cu','src/inference/cuda_attention_probe.cpp','tests/cuda/test_cuda_attention.cpp',
         'scripts/verify_cuda_attention.py','include/data/cuda_linear_opt.hpp','src/inference/cuda_linear_opt.cu',
         'src/inference/cuda_linear_opt_probe.cpp','tests/cuda/test_cuda_linear_opt.cpp','scripts/verify_cuda_linear_opt.py')

SOURCES += ('include/data/cuda_norm_attention_opt.hpp','src/inference/cuda_norm_attention_opt.cu','src/inference/cuda_norm_attention_opt_probe.cpp','tests/cuda/test_cuda_norm_attention_opt.cpp','scripts/verify_cuda_norm_attention_opt.py')

def frozen(artifacts):
    pins=json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    raw=FIXTURE.read_bytes().replace(b'\r\n',b'\n')
    require(sha(raw)==FIXTURE_SHA256,'fixture hash mismatch')
    fixture=json.loads(raw)
    require(fixture['atol']==1e-3 and fixture['rtol']==1e-4,'tolerance drift')
    require(file_sha(artifacts/'manifest.json')==fixture['input_manifest_sha256']==pins['manifest.json'],'manifest mismatch')
    require(len(fixture['cases'])==6 and set(fixture['weights_sha256'])=={'trained','tiny_random','tiny_window8'},'fixture cases')
    for model,h in fixture['weights_sha256'].items():
        require(file_sha(artifacts/model/'weights.bin')==h==pins[f'{model}/weights.bin'],f'{model} weights mismatch')
    return fixture

def invoke(exe,weights,ids):
    p=subprocess.run([str(exe),str(weights),*map(str,ids)],capture_output=True,text=True,timeout=180,check=True)
    return json.loads(p.stdout)

def verify(artifacts,build,raw_out=None):
    fixture=frozen(artifacts)
    suffix='.exe' if platform.system()=='Windows' else ''
    gpu=build/('data_cuda_norm_attention_opt_probe'+suffix);naive=build/('data_cuda_attention_probe'+suffix);cpu=build/('data_cpu_ops_probe'+suffix)
    cases=[]; raw_cases=[]
    for case in fixture['cases']:
        model=case['model'];ids=case['tokens'];weights=artifacts/model/'weights.bin'
        actual=invoke(gpu,weights,ids);repeat=invoke(gpu,weights,ids);seq=invoke(cpu,weights,ids); baseline=invoke(naive,weights,ids)
        require(actual==repeat,'GPU diagnostic repeat mismatch')
        require(set(actual)==set(GPU_STAGES) and set(seq)==set(STAGES),'stage set mismatch')
        stats={s:{'pytorch':compare(actual[s],case['stages'][s],1e-3,1e-4),'cpu':compare(actual[s],seq[s],1e-3,1e-4),'naive':compare(actual[s],baseline[s],1e-3,1e-4)} for s in GPU_STAGES}
        raw_cases.append({'model':model,'tokens':ids,'gpu':actual,'cpu':seq,'naive':baseline})
        cases.append({'model':model,'tokens':ids,'repeat_exact':True,'stages':stats})
        print(f'PASS: {model} N={len(ids)}: {len(stats)} GPU stages; max abs PyTorch={max(v["pytorch"]["max_abs"] for v in stats.values()):.9g}',flush=True)
    # Invalid host-side CLI inputs. No CUDA kernel is launched for these inputs.
    weights=artifacts/'tiny_random/weights.bin'
    for ids in ([],[-1],[1024],['1x'],[0]*33):
        p=subprocess.run([str(gpu),str(weights),*map(str,ids)],capture_output=True,text=True,timeout=60)
        require(p.returncode==1,'invalid input did not produce controlled rejection')
    if raw_out is not None:
        with raw_out.open('x',encoding='utf-8',newline='\n') as f:json.dump(raw_cases,f,allow_nan=False);f.write('\n')
    return {'schema_version':1,'scope':'optimized norm and attention first-block diagnostic; no optimized full engine',
            'platform':platform.platform(),'python':platform.python_version(),'atol':1e-3,'rtol':1e-4,
            'fixture_sha256':FIXTURE_SHA256,'input_manifest_sha256':fixture['input_manifest_sha256'],'weights_sha256':fixture['weights_sha256'],
            'executable_sha256':{gpu.name:file_sha(gpu),cpu.name:file_sha(cpu),naive.name:file_sha(naive)},
            'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
            'cases':cases,'weight_roundtrip_verified_models':3,'invalid_cli_rejected':5,'stages_verified':sum(len(c['stages']) for c in cases),
            'values_verified':sum(v['pytorch']['values'] for c in cases for v in c['stages'].values()),
            'max_abs_pytorch':max(v['pytorch']['max_abs'] for c in cases for v in c['stages'].values()),
            'max_abs_cpu':max(v['cpu']['max_abs'] for c in cases for v in c['stages'].values()),
            'max_abs_naive':max(v['naive']['max_abs'] for c in cases for v in c['stages'].values())}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build-cuda');p.add_argument('--out',type=Path,required=True);p.add_argument('--raw-out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists() and not a.raw_out.exists() and a.out.resolve()!=a.raw_out.resolve(),'report already exists or paths collide');a.out.parent.mkdir(parents=True,exist_ok=True);a.raw_out.parent.mkdir(parents=True,exist_ok=True);report=verify(a.artifacts.resolve(),a.build_dir.resolve(),a.raw_out.resolve())
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {report["stages_verified"]} GPU stages, {report["values_verified"]} values per comparison')
if __name__=='__main__':main()
