"""Run the formal T4 C++/Torch benchmark; retain raw traces and logs on failure."""
import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path
from benchmark_complementary import ROOT, PIN, read, prior, require, file_sha
from package_complementary_colab import verify_members
from import_references import run as verify_refs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(not out.exists() and ROOT not in out.parents,'new evidence outside repo')
    logs=ROOT/'artifacts/f10_t03b_logs';logs.mkdir(parents=True,exist_ok=False);build=ROOT/'build-cuda';mf=ROOT/'COLAB_BUNDLE_MANIFEST.json'
    status={'schema_version':1,'task':'F10-T03B','status':'failed','commands':[],'platform':platform.platform(),'python':platform.python_version(),'logical_cpus':os.cpu_count(),'affinity_cpus':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None}
    quota=Path('/sys/fs/cgroup/cpu.max');status['cpu_max']=quota.read_text().strip() if quota.is_file() else None
    def run(name,cmd,env=None):
        print('RUN:',name,flush=True);r=subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace');(logs/f'{name}.txt').write_text(r.stdout,encoding='utf-8');status['commands'].append({'name':name,'argv':list(map(str,cmd)),'exit_code':r.returncode});print(r.stdout[-4000:],flush=True);require(r.returncode==0,name+' failed');return r.stdout
    try:
        require(not build.exists(),'fresh build');m=read(mf);require(m['task']=='F10-T03B' and m['git_head'].startswith('bb3c658') and m['branch']=='feature/complementary-scoreboard','bundle identity');status['bundle_manifest_sha256']=file_sha(mf)
        require(PIN in m['files'],'prior validation pin missing');verify_members(m['files']);prior();verify_refs(verify_only=True)
        gpu=run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);rows=gpu.strip().splitlines();require(len(rows)==1 and 'T4' in rows[0] and rows[0].split(',')[1].strip()=='7.5','select T4')
        for name,cmd in [('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake_version',['cmake','--version']),('lscpu',['lscpu'])]:run(name,cmd)
        run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
        for n in ('CMakeCache.txt','compile_commands.json','cuda_batch_scaled.cu'):(logs/n).write_bytes((build/n).read_bytes())
        original=(ROOT/'src/inference/cuda_batch.cu').read_text(encoding='utf-8');expected=original.replace('if(bytes_>default_max_weight_bytes)','if(bytes_>4ULL*1024*1024*1024)').replace('make_cuda_batch(','make_cuda_batch_scaled(');require((build/'cuda_batch_scaled.cu').read_text(encoding='utf-8')==expected,'scaled kernel derivation')
        run('build',['cmake','--build',build,'--parallel','2']);run('ctest',['ctest','--test-dir',build,'--output-on-failure'])
        run('python',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_*.py','-v'],dict(os.environ,DATA_BPE_CODEC=str(build/'data_bpe_codec')))
        # Use the installed HF package if present; install a pinned version only if absent.
        import importlib.util
        if importlib.util.find_spec('tokenizers') is None:
            run('install_tokenizers',[sys.executable,'-m','pip','install','tokenizers==0.22.2'])
        run('runtime_versions',[sys.executable,'-c','import numpy, torch, tokenizers; print(numpy.__version__, torch.__version__, tokenizers.__version__)'])
        report=logs/'measurements'
        run('formal',[sys.executable,'-u','scripts/benchmark_complementary.py','--build-dir',build,'--mode','formal','--out',report])
        run('audit',[sys.executable,'scripts/benchmark_complementary.py','--verify','--mode','formal','--out',report,'--build-dir',build])
        status['status']='pass'
    except Exception as exc:
        status['failure_type']=type(exc).__name__;status['failure_message']=str(exc);detail=traceback.format_exc();(logs/'failure.txt').write_text(detail,encoding='utf-8');print(detail,file=sys.stderr,flush=True);raise
    finally:
        (logs/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            if mf.is_file():z.write(mf,mf.name)
            for f in sorted(logs.rglob("*")):
                if f.is_file():z.write(f,f.relative_to(logs).as_posix())
        print('EVIDENCE:',out,flush=True)
    print('PASS: F10-T03B formal complementary scoreboard')
if __name__=='__main__':main()
