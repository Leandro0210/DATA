"""Run all remaining experimental tasks in one Colab session; preserve raw failures too."""
import argparse,hashlib,json,os,platform,shutil,subprocess,sys,tempfile,traceback,zipfile
from pathlib import Path
from package_f10_final_colab import ROOT,MANIFEST,TASK,verify,sha,require

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'fresh output outside repo');out.parent.mkdir(parents=True,exist_ok=True)
    build=ROOT/'build-f10-final';require(not build.exists(),'fresh build');env=dict(os.environ,RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='true',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    os.environ.update({k:env[k] for k in ('RAYON_NUM_THREADS','TOKENIZERS_PARALLELISM','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    with tempfile.TemporaryDirectory(prefix='f10_final_') as td:
        d=Path(td);status=dict(task=TASK,status='failed',stages={},commands=[],python=platform.python_version(),platform=platform.platform(),cpu_count=os.cpu_count())
        def run(name,cmd,timeout=1200):
            cmd=list(map(str,cmd));print('RUN:',name,flush=True);log=d/(name+'.log')
            with log.open('wb') as f:
                try:code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
                except (OSError,subprocess.TimeoutExpired) as e:f.write(('\n'+repr(e)+'\n').encode());code=None
            status['commands'].append(dict(name=name,argv=cmd,exit_code=code));print(log.read_text(errors='replace')[-5000:],flush=True);require(code==0,name+' failed')
        try:
            m=json.loads((ROOT/MANIFEST).read_text());status['bundle_members']=verify(ROOT,m);status['bundle_manifest_sha256']=sha((ROOT/MANIFEST).read_bytes());shutil.copyfile(ROOT/MANIFEST,d/MANIFEST)
            run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);gpu=(d/'gpu.log').read_text().strip().splitlines();require(len(gpu)==1 and 'T4' in gpu[0] and gpu[0].split(',')[1].strip()=='7.5','T4 SM75 required')
            for name,cmd in [('nvidia_smi',['nvidia-smi']),('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake',['cmake','--version']),('lscpu',['lscpu']),('memory',['free','-h']),('versions',[sys.executable,'-c','import torch,tokenizers; print(torch.__version__,torch.version.cuda,tokenizers.__version__)'])]:run(name,cmd)
            run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_PROJECT_DATA_INCLUDE='+str(ROOT/'cmake/F10_T04BFinal.cmake')]);run('build',['cmake','--build',build,'--parallel','2']);run('ctest',['ctest','--test-dir',build,'--output-on-failure']);run('python_tests',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_f10_final.py','-v'])
            for n in ('CMakeCache.txt','compile_commands.json'):shutil.copyfile(build/n,d/n)
            status['executables']={n:sha((build/n).read_bytes()) for n in ('data_f10_encode','data_f10_server_benchmark','data_f10_kernel_events','data_bpe_cli','data_bpe_mt_cli','data_bpe_cuda_cli','data_bpe_cuda_opt_cli','data_generate')}
            status['generated_sources']={f.name:sha(f.read_bytes()) for f in sorted((build/'f10_final_sources').iterdir()) if f.is_file()}
            for f in (build/'f10_final_sources').iterdir():
                if f.is_file():shutil.copyfile(f,d/('generated_'+f.name))
            from benchmark_f10_final import documents,train,encoding,serving,kernels
            docs={s:documents(s) for s in ('train','val','test')}
            for name,work in [('bpe_training',lambda p:train(build,p,docs['train'])),('bpe_encoding',lambda p:encoding(build,p,docs)),('server_batch',lambda p:serving(build,p)),('kernel_events',lambda p:kernels(build,p))]:
                folder=d/name;folder.mkdir();print('STAGE:',name,flush=True)
                try:work(folder);status['stages'][name]={'status':'PASS'};print('PASS:',name,flush=True)
                except Exception as e:status['stages'][name]={'status':'FAIL','error':repr(e)};(folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('FAIL:',name,repr(e),flush=True)
            status['status']='pass' if all(x['status']=='PASS' for x in status['stages'].values()) else 'partial'
        except Exception as e:
            status['failure']=repr(e);(d/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
        finally:
            (d/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');hashes={f.relative_to(d).as_posix():sha(f.read_bytes()) for f in sorted(d.rglob('*')) if f.is_file()};(d/'evidence_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
            with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(d).as_posix())
            with zipfile.ZipFile(out) as z:require(z.testzip() is None and set(z.namelist())==set(hashes)|{'evidence_manifest.json'} and all(sha(z.read(n))==h for n,h in hashes.items()),'evidence integrity')
            print('EVIDENCE:',out,flush=True)
        print('FINAL EXPERIMENT STATUS:',status['status'],json.dumps(status['stages']),flush=True)
        if status['status']!='pass':sys.exit(1)
if __name__=='__main__':main()
