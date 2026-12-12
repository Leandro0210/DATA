"""Check parallel first-block operations against CPU seq and frozen PyTorch fixtures."""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from verify_cpu_ops import FIXTURE, FIXTURE_SHA256, SOURCES as SEQ_SOURCES, STAGES, compare
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require, sha

WORKERS=(1,2,4,8,16)
SOURCES=SEQ_SOURCES+('include/data/thread_pool.hpp','src/inference/thread_pool.cpp',
    'include/data/cpu_ops_mt.hpp','src/inference/cpu_ops_mt.cpp','src/inference/cpu_ops_mt_probe.cpp',
    'tests/unit/test_cpu_ops_mt.cpp','scripts/verify_cpu_ops_mt.py')


def run(exe,weights,ids,workers=None):
    args=[str(exe),str(weights)]+([] if workers is None else [str(workers)])+list(map(str,ids))
    return json.loads(subprocess.check_output(args,text=True,timeout=120))


def verify(artifacts,seq,mt):
    fixture=FIXTURE.read_bytes().replace(b'\r\n',b'\n')
    require(sha(fixture)==FIXTURE_SHA256,'fixture hash mismatch')
    ref=json.loads(fixture)
    pins=json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    require(ref['atol']==1e-3 and ref['rtol']==1e-4,'tolerance drift')
    require(file_sha(artifacts/'manifest.json')==ref['input_manifest_sha256']==pins['manifest.json'],'manifest mismatch')
    require(len(ref['cases'])==6 and set(ref['weights_sha256'])=={'trained','tiny_random','tiny_window8'},'fixture cases')
    for name,digest in ref['weights_sha256'].items():
        require(file_sha(artifacts/name/'weights.bin')==digest==pins[f'{name}/weights.bin'],f'{name} weights hash')
    results=[]
    for case in ref['cases']:
        model=case['model'];ids=case['tokens'];w=artifacts/model/'weights.bin';expected=case['stages']
        baseline=run(seq,w,ids)
        require(set(baseline)==set(expected)==set(STAGES),'stage set')
        for workers in WORKERS:
            actual=run(mt,w,ids,workers)
            repeat=run(mt,w,ids,workers)
            require(actual==repeat,'nondeterministic repeat')
            require(set(actual)==set(STAGES),'stage set')
            stages={}
            for stage in STAGES:
                stages[stage]={'pytorch':compare(actual[stage],expected[stage],1e-3,1e-4),
                               'sequential':compare(actual[stage],baseline[stage],1e-3,1e-4)}
            max_pt=max(s['pytorch']['max_abs'] for s in stages.values())
            max_seq=max(s['sequential']['max_abs'] for s in stages.values())
            results.append({'model':model,'tokens':ids,'workers':workers,'stages':stages,
                            'repeat_exact':True,'max_abs_pytorch':max_pt,'max_abs_sequential':max_seq})
            print(f'PASS: {model} N={len(ids)} workers={workers}: PyTorch={max_pt:.9g}, seq={max_seq:.9g}')
    invalid=0
    w=artifacts/'tiny_random/weights.bin'
    for args in (['0','1'],['257','1'],['bad','1'],['4'],['4','-1'],['4','1024']):
        result=subprocess.run([str(mt),str(w),*args],capture_output=True,text=True,timeout=30)
        require(result.returncode!=0,f'invalid arguments accepted: {args}');invalid+=1
    return {'schema_version':1,'platform':platform.platform(),'python':platform.python_version(),
        'executable_sha256':file_sha(mt),'sequential_executable_sha256':file_sha(seq),
        'fixture_sha256':sha(fixture),'input_manifest_sha256':pins['manifest.json'],'weights_sha256':ref['weights_sha256'],
        'atol':1e-3,'rtol':1e-4,'workers':list(WORKERS),'invalid_cli_rejected':invalid,
        'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
        'cases':results,'stages_verified':sum(len(r['stages']) for r in results),
        'values_verified':sum(s['pytorch']['values'] for r in results for s in r['stages'].values()),
        'max_abs_pytorch':max(r['max_abs_pytorch'] for r in results),
        'max_abs_sequential':max(r['max_abs_sequential'] for r in results)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F05_T01_ops_mt_windows.json');a=p.parse_args()
    require(not a.out.exists(),'report already exists');suffix='.exe' if platform.system()=='Windows' else ''
    r=verify(a.artifacts.resolve(),(a.build_dir/('data_cpu_ops_probe'+suffix)).resolve(),(a.build_dir/('data_cpu_ops_mt_probe'+suffix)).resolve())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {len(r["cases"])} cases, {r["stages_verified"]} stages, {r["values_verified"]} values per comparison; report: {a.out}')

if __name__=='__main__':main()
