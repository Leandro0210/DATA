"""Run real T4 build, regression tests and controlled benchmarks; archive raw timing and capture evidence."""
import argparse
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from verify_cuda_transformer import ROOT, ARTIFACTS, frozen, require, file_sha
from benchmark_cuda_inference import controls
from import_references import run as verify_refs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(not out.exists() and ROOT not in out.parents,'evidence ZIP must be new and outside repo')
    logs=ROOT/'artifacts/f06_t04_logs';logs.mkdir(parents=True,exist_ok=False)
    build=ROOT/'build-cuda';require(not build.exists(),'use fresh CUDA build directory')
    status={'schema_version':1,'task':'F06-T04','status':'failed','commands':[],'platform':platform.platform(),'python':platform.python_version()}
    def run(name,cmd,env=None,show=True):
        print('RUN:',name,flush=True)
        result=subprocess.run([str(x) for x in cmd],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        (logs/f'{name}.txt').write_text(result.stdout,encoding='utf-8')
        status['commands'].append({'name':name,'argv':[str(x) for x in cmd],'exit_code':result.returncode})
        if show:print(result.stdout[-3500:],flush=True)
        require(result.returncode==0,f'{name} failed; see evidence logs')
        return result.stdout
    try:
        manifest=json.loads((ROOT/'COLAB_BUNDLE_MANIFEST.json').read_text(encoding='utf-8'));require(manifest['task']=='F06-T04','wrong bundle')
        for n,h in manifest['files'].items():require(file_sha(ROOT/n)==h,f'bundle hash mismatch: {n}')
        status['bundle_manifest_sha256']=file_sha(ROOT/'COLAB_BUNDLE_MANIFEST.json')
        verify_refs(verify_only=True);controls(ARTIFACTS,True);controls(ARTIFACTS,False)
        gpu=run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader'])
        rows=[s.strip().split(',') for s in gpu.strip().splitlines()];require(len(rows)==1 and len(rows[0])==4 and 'T4' in rows[0][0] and rows[0][1].strip()=='7.5','select one NVIDIA T4 runtime')
        run('nvidia_smi',['nvidia-smi']);run('lscpu',['lscpu']);run('nvcc',['nvcc','--version']);run('gcc',['g++','--version']);run('cmake_version',['cmake','--version']);run('sanitizer_version',['compute-sanitizer','--version'])
        run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
        for name in ('CMakeCache.txt','compile_commands.json'):
            (logs/name).write_bytes((build/name).read_bytes())
        run('build',['cmake','--build',build,'--parallel','2'])
        run('ctest',['ctest','--test-dir',build,'--output-on-failure'])
        env=dict(os.environ,DATA_BPE_CODEC=str(build/'data_bpe_codec'))
        run('python',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_*.py','-v'],env)
        for mode in ('smoke','formal'):
            report=logs/f'F06_T04_{mode}_colab.json';capture=logs/f'F06_T04_{mode}_logits.f32'
            cmd=[sys.executable,'scripts/benchmark_cuda_inference.py','--build-dir',build,'--out',report,'--capture',capture]
            run(mode,cmd+(['--smoke'] if mode=='smoke' else []))
            run(mode+'_audit',[sys.executable,'scripts/benchmark_cuda_inference.py','--build-dir',build,'--verify-report',report,'--capture',capture])
        run('nvidia_smi_after',['nvidia-smi'])
        status['status']='pass'
    except Exception as exc:
        status['error']=repr(exc)
        raise
    finally:
        (logs/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
        out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(ROOT/'COLAB_BUNDLE_MANIFEST.json','COLAB_BUNDLE_MANIFEST.json')
            for f in sorted(logs.iterdir()):z.write(f,f.name)
        print(f'EVIDENCE: {out}',flush=True)
    print('PASS: F06-T04 real CUDA benchmark')
if __name__=='__main__':main()
