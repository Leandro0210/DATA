"""Build and validate the real inference server on a real T4; archive logs even on failure."""
import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path
from verify_generation import ROOT, ARTIFACTS, MERGES, MERGES_SHA, inputs, require, file_sha
from import_references import run as verify_refs
from verify_inference_server import prior, audit_probe

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(not out.exists() and ROOT not in out.parents,'new evidence outside repo')
    logs=ROOT/'artifacts/f09_t02_logs';logs.mkdir(parents=True,exist_ok=False);build=ROOT/'build-cuda';require(not build.exists(),'fresh build')
    status={'schema_version':1,'task':'F09-T02','status':'failed','commands':[],'platform':platform.platform(),'python':platform.python_version()}
    def run(name,cmd,env=None):
        print('RUN:',name,flush=True);r=subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace');(logs/f'{name}.txt').write_text(r.stdout,encoding='utf-8');status['commands'].append({'name':name,'argv':list(map(str,cmd)),'exit_code':r.returncode});print(r.stdout[-2000:],flush=True);require(r.returncode==0,name+' failed');return r.stdout
    try:
        mf=ROOT/'COLAB_BUNDLE_MANIFEST.json';m=json.loads(mf.read_text(encoding='utf-8'));require(m['task']=='F09-T02' and m['git_head'].startswith('a05bf9d'),'bundle identity')
        for n,h in m['files'].items():require(file_sha(ROOT/n)==h,'bundle hash '+n)
        status['bundle_manifest_sha256']=file_sha(mf)
        require('docs/evidence/F08_T03_validation.json' in m['files'],'bundle missing F08-T03 validation pin; regenerate with corrected packager')
        prior();verify_refs(verify_only=True);inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'tokenizer pin')
        gpu=run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);rows=gpu.strip().splitlines();require(len(rows)==1 and 'T4' in rows[0] and rows[0].split(',')[1].strip()=='7.5','select T4')
        for name,cmd in [('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake_version',['cmake','--version']),('lscpu',['lscpu'])]:run(name,cmd)
        run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
        for n in ('CMakeCache.txt','compile_commands.json'):(logs/n).write_bytes((build/n).read_bytes())
        run('build',['cmake','--build',build,'--parallel','2']);run('ctest',['ctest','--test-dir',build,'--output-on-failure'])
        run('python',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_*.py','-v'],dict(os.environ,DATA_BPE_CODEC=str(build/'data_bpe_codec')))
        report=logs/'F09_T02_server_colab.json'
        run('server',[sys.executable,'scripts/verify_inference_server.py','--build-dir',build,'--cuda','--out',report])
        run('server_audit',[sys.executable,'scripts/verify_inference_server.py','--verify-report',report])
        run('sanitizer_version',['compute-sanitizer','--version'])
        result=json.loads(report.read_text(encoding='utf-8'))
        for backend in ('cuda-naive','cuda-opt'):
            san=logs/f'memcheck_{backend}.log'
            raw=run('memcheck_'+backend,['compute-sanitizer','--tool','memcheck','--error-exitcode','91','--log-file',san,build/'data_inference_server_probe',ARTIFACTS/'trained/weights.bin',MERGES,backend,'4'])
            require('ERROR SUMMARY: 0 errors' in san.read_text(encoding='utf-8'),'memcheck errors')
            audit_probe(json.loads(raw),result['isolated'][backend],backend,4)
        status['status']='pass'
    except Exception as exc:
        status['failure_type']=type(exc).__name__
        status['failure_message']=str(exc)
        detail=traceback.format_exc()
        (logs/'failure.txt').write_text(detail,encoding='utf-8')
        print(detail,file=sys.stderr,flush=True)
        raise
    finally:
        (logs/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(ROOT/'COLAB_BUNDLE_MANIFEST.json','COLAB_BUNDLE_MANIFEST.json')
            for f in sorted(logs.iterdir()):z.write(f,f.name)
        print('EVIDENCE:',out,flush=True)
    print('PASS: F09-T02 real CUDA concurrent inference validation')
if __name__=='__main__':main()
