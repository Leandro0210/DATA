"""Build and validate the unified generator on a real T4; archive logs even on failure."""
import argparse
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from verify_generation import ROOT, ARTIFACTS, MERGES, MERGES_SHA, inputs, require, file_sha, args
from import_references import run as verify_refs
from package_generation_colab import prior

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(not out.exists() and ROOT not in out.parents,'new evidence outside repo')
    logs=ROOT/'artifacts/f08_t02_logs';logs.mkdir(parents=True,exist_ok=False);build=ROOT/'build-cuda';require(not build.exists(),'fresh build')
    status={'schema_version':1,'task':'F08-T02','status':'failed','commands':[],'platform':platform.platform(),'python':platform.python_version()}
    def run(name,cmd,env=None):
        print('RUN:',name,flush=True);r=subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace');(logs/f'{name}.txt').write_text(r.stdout,encoding='utf-8');status['commands'].append({'name':name,'argv':list(map(str,cmd)),'exit_code':r.returncode});print(r.stdout[-2000:],flush=True);require(r.returncode==0,name+' failed');return r.stdout
    try:
        mf=ROOT/'COLAB_BUNDLE_MANIFEST.json';m=json.loads(mf.read_text(encoding='utf-8'));require(m['task']=='F08-T02' and m['git_head'].startswith('82874e8'),'bundle identity')
        for n,h in m['files'].items():require(file_sha(ROOT/n)==h,'bundle hash '+n)
        status['bundle_manifest_sha256']=file_sha(mf);prior();verify_refs(verify_only=True);inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'tokenizer pin')
        gpu=run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);rows=gpu.strip().splitlines();require(len(rows)==1 and 'T4' in rows[0] and rows[0].split(',')[1].strip()=='7.5','select T4')
        for name,cmd in [('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake_version',['cmake','--version']),('sanitizer_version',['compute-sanitizer','--version'])]:run(name,cmd)
        run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
        for n in ('CMakeCache.txt','compile_commands.json'):(logs/n).write_bytes((build/n).read_bytes())
        run('build',['cmake','--build',build,'--parallel','2']);run('ctest',['ctest','--test-dir',build,'--output-on-failure'])
        run('python',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_*.py','-v'],dict(os.environ,DATA_BPE_CODEC=str(build/'data_bpe_codec')))
        run('verify',[sys.executable,'scripts/verify_generation.py','--build-dir',build,'--cuda','--out',logs/'F08_T02_generation_colab.json'])
        for backend in ('cuda-naive','cuda-opt'):
            cmd=args(build/'data_generate',ARTIFACTS/'trained/weights.bin',MERGES,backend,'La selección boliviana de fútbol'.encode(),4,(.8,40,.9))
            cmd[cmd.index('--trace')+1]='0'
            text=run('memcheck_'+backend,['compute-sanitizer','--tool','memcheck','--error-exitcode','91',*cmd]);require('ERROR SUMMARY: 0 errors' in text,'memcheck summary')
        status['status']='pass'
    finally:
        (logs/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(ROOT/'COLAB_BUNDLE_MANIFEST.json','COLAB_BUNDLE_MANIFEST.json')
            for f in sorted(logs.iterdir()):z.write(f,f.name)
        print('EVIDENCE:',out,flush=True)
    print('PASS: F08-T02 real CUDA generation validation')
if __name__=='__main__':main()
