"""Run the T4 diagnostic with immutable bundle verification and retain failures."""
import argparse, json, os, platform, re, shutil, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
from package_f10_profile_colab import ROOT,MANIFEST,verify,require,sha
from audit_f10_profile import audit_folder

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'fresh evidence outside repo')
    build=ROOT/'build-f10-profile';require(not build.exists(),'fresh build required');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='f10_profile_') as td:
        d=Path(td);status={'task':'F10-T04B.1','status':'failed','commands':[],'ncu':{'status':'NOT RUN'},'python':platform.python_version(),'platform':platform.platform(),'cpu_count':os.cpu_count()}
        def run(name,cmd,required=True,timeout=1200):
            cmd=list(map(str,cmd));print('RUN:',name,flush=True);log=d/(name+'.log')
            with log.open('wb') as f:
                try:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=timeout);code=r.returncode
                except (OSError,subprocess.TimeoutExpired) as e:f.write(('\n'+repr(e)+'\n').encode());code=None
            status['commands'].append({'name':name,'argv':cmd,'exit_code':code});print(log.read_text(errors='replace')[-3500:],flush=True)
            if required:require(code==0,name+' failed')
            return code
        try:
            m=json.loads((ROOT/MANIFEST).read_text());status['bundle_members']=verify(ROOT,m);status['bundle_manifest_sha256']=sha((ROOT/MANIFEST).read_bytes());shutil.copyfile(ROOT/MANIFEST,d/MANIFEST)
            run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);gpu=(d/'gpu.log').read_text().strip().splitlines();require(len(gpu)==1 and 'T4' in gpu[0] and gpu[0].split(',')[1].strip()=='7.5','T4 SM75 required')
            for name,cmd in [('nvidia_smi',['nvidia-smi']),('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake',['cmake','--version']),('lscpu',['lscpu']),('memory',['free','-h']),('torch',[sys.executable,'-c','import torch; print(torch.__version__,torch.version.cuda)']),('nsys',['nsys','--version'])]:run(name,cmd)
            run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_PROJECT_DATA_INCLUDE='+str(ROOT/'cmake/F10_T04B1Profile.cmake')]);run('build',['cmake','--build',build,'--parallel','2']);run('ctest',['ctest','--test-dir',build,'--output-on-failure']);run('python_tests',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_f10_profile.py','-v'])
            for n in ('CMakeCache.txt','compile_commands.json'):shutil.copyfile(build/n,d/n)
            exe=build/'data_f10_profile';status['executable_sha256']=sha(exe.read_bytes())
            weights=ROOT/'artifacts/inference/f03_base_v1/trained/weights.bin';merges=ROOT/'models/bpe/cpu_seq/merges.tsv';prompt=d/'prompt.txt';prompt.write_bytes(('El fútbol boliviano tiene una larga historia. La selección nacional y los clubes compiten en el campeonato. '*2).encode('utf-8'))
            for b in (1,16):
                for backend in ('data','torch'):
                    name=f'{backend}_b{b}';prefix=d/name;worker=[exe] if backend=='data' else [sys.executable,'-u',ROOT/'scripts/torch_f10_profile.py'];args=[weights,merges,prompt,b,prefix.with_suffix('.fp32')]
                    run(name,['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--stats=true','--force-overwrite=true','--output='+str(prefix),*worker,*args]);rep=prefix.with_suffix('.nsys-rep');db=prefix.with_suffix('.sqlite')
                    require(rep.is_file(),'missing report '+name)
                    if not db.is_file():run('export_'+name,['nsys','export','--type=sqlite','--output='+str(db),rep])
                    require(db.is_file(),'missing sqlite '+name)
            result=audit_folder(d,merges);(d/'profile_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('PASS: four timelines and equal-history logits',flush=True)
            # Test actual counter access, not just installation. This single launch is diagnostic only.
            version=run('ncu_version',['ncu','--version'],required=False)
            if version==0:
                code=run('ncu_probe',['ncu','--target-processes','all','--launch-count','1','--metrics','dram__bytes_read.sum,dram__bytes_write.sum','--page','details','--csv',exe,weights,merges,prompt,1,d/'ncu_probe.fp32'],required=False,timeout=300)
                log=(d/'ncu_probe.log').read_text(errors='replace');measured=code==0 and all(re.search(r'(?m)^.*"'+re.escape(metric)+r'"[^\r\n]*"[0-9][0-9,. ]*"',log) for metric in ('dram__bytes_read.sum','dram__bytes_write.sum')) and '==ERROR==' not in log
                status['ncu']={'status':'PASS' if measured else 'BLOCKED','exit_code':code,'scope':'one profiled launch, not whole-engine DRAM measurement','permission_error_observed':'ERR_NVGPUCTRPERM' in log}
            else:status['ncu']={'status':'BLOCKED','reason':'ncu version command failed; see exact log','exit_code':version}
            status['status']='pass' if status['ncu']['status']=='PASS' else 'partial'
        except Exception as e:
            status['failure']=repr(e);(d/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
        finally:
            (d/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
            hashes={f.relative_to(d).as_posix():sha(f.read_bytes()) for f in sorted(d.rglob('*')) if f.is_file()};(d/'evidence_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
            with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(d).as_posix())
            with zipfile.ZipFile(out) as z:
                require(z.testzip() is None and set(z.namelist())==set(hashes)|{'evidence_manifest.json'},'evidence archive closure')
                require(all(sha(z.read(n))==h for n,h in hashes.items()),'evidence archive hashes')
            print('EVIDENCE:',out,flush=True)
        print('PROFILE STATUS:',status['status'],'NCU:',status['ncu'],flush=True)
if __name__=='__main__':main()
