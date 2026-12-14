"""F10-T03A diagnostic rerun, preserving original tolerances and all raw captures."""
import argparse, hashlib, json, os, shutil, struct, subprocess, sys, traceback, zipfile
from pathlib import Path
from types import SimpleNamespace


def diagnose(v, report, blob):
    """Inspect all groups without replacing the original strict audit."""
    import numpy as np
    offset=0; result=[]
    for c,a in zip(v.plan(report['mode'],report['torch_cpu']),report['cases']):
        ctrl=v.control(c); b=c['batch']; vocab=1024
        stages=[]
        for i,k in enumerate(ctrl['rounds']):
            if k['initial']:stages.extend((i,'prefill',s) for s in range(b))
            stages.extend((i,'sampling-input' if c['kind']=='sample' else 'decode',s) for s in range(b))
        size=len(stages)*vocab*4
        ref=np.frombuffer(blob[offset:offset+size],dtype='<f4').reshape(-1,vocab).astype(np.float64)
        reference=a['backends'][0]
        for label,x in zip(c['labels'],a['backends']):
            raw=blob[offset:offset+size];offset+=size
            v.require(len(raw)==size and v.sha(raw)==x['capture_sha256'],'diagnostic capture integrity')
            arr=np.frombuffer(raw,dtype='<f4').reshape(-1,vocab).astype(np.float64)
            error=np.abs(arr-ref); ratio=error/(.001+.0001*np.abs(ref))
            worst=int(np.argmax(ratio)); ri,tok=divmod(worst,vocab); rd,phase,slot=stages[ri]
            ids_diff=[]
            for j,(row,rrow) in enumerate(zip(x['rows'],reference['rows'])):
                if (row['input_ids'],row['sampled_ids'])!=(rrow['input_ids'],rrow['sampled_ids']):
                    ids_diff.append(dict(round=j,input_ids=row['input_ids'],reference_input_ids=rrow['input_ids'],sampled_ids=row['sampled_ids'],reference_sampled_ids=rrow['sampled_ids']))
            argmax=np.flatnonzero(arr.argmax(axis=1)!=ref.argmax(axis=1))
            per_vector=ratio.max(axis=1); bad=np.flatnonzero(per_vector>1)
            def vector_info(k):
                k=int(k); i,p,s=stages[k]; t=int(ratio[k].argmax()); return dict(round=i,phase=p,slot=s,token=t,actual=float(arr[k,t]),reference=float(ref[k,t]),absolute_error=float(error[k,t]),tolerance_fraction=float(ratio[k,t]),actual_argmax=int(arr[k].argmax()),reference_argmax=int(ref[k].argmax()))
            group=dict(case=c['id'],backend=label,reference=reference['label'],logits=int(arr.size),max_abs=float(error.max()),max_tolerance_fraction=float(ratio.max()),failed_logits=int((ratio>1).sum()),failed_vectors=len(bad),argmax_mismatches=len(argmax),trajectory_mismatches=len(ids_diff),worst=vector_info(ri),first_failed_vectors=[vector_info(k) for k in bad[:10]],first_argmax_mismatches=[vector_info(k) for k in argmax[:10]],first_trajectory_mismatches=ids_diff[:3])
            result.append(group)
            print(f"DIAG {c['id']} {label}: abs={group['max_abs']:.9g}, tolerance_fraction={group['max_tolerance_fraction']:.9g}, failed_logits={group['failed_logits']}, argmax={len(argmax)}, trajectory={len(ids_diff)}",flush=True)
            if len(bad) or len(argmax) or ids_diff:print('  WORST:',json.dumps(group['worst']),flush=True)
    v.require(offset==len(blob),'diagnostic trailing bytes')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    root=args.root.resolve();out=args.out.resolve();assert root.is_dir() and root not in out.parents and not out.exists(),'new evidence outside repo required'
    sys.path.insert(0,str(root/'scripts'));os.chdir(root)
    import benchmark_sampled as v
    from package_sampled_colab import verify_members
    from import_references import run as verify_refs
    assert v.ROOT==root,'repo root mismatch'
    logs=root/'artifacts/f10_t03a_diagnostic';logs.mkdir(parents=True,exist_ok=False)
    build=root/'build-cuda'; mf=root/'COLAB_BUNDLE_MANIFEST.json'
    status=dict(task='F10-T03A',kind='diagnostic-rerun',status='failed',commands=[],reused_build=build.exists(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def run(name,cmd,env=None):
        print('RUN:',name,flush=True);cmd=list(map(str,cmd));r=subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace');(logs/f'{name}.txt').write_text(r.stdout,encoding='utf-8');status['commands'].append(dict(name=name,argv=cmd,exit_code=r.returncode));print(r.stdout[-3000:],flush=True);v.require(r.returncode==0,name+' failed');return r.stdout
    original_audit=v.audit
    try:
        m=v.read(mf);v.require(m['task']=='F10-T03A' and m['git_head'].startswith('6b0039c') and m['branch']=='feature/sampled-scoreboard','bundle identity');verify_members(m['files']);v.prior();verify_refs(verify_only=True)
        gpu=run('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);v.require(len(gpu.strip().splitlines())==1 and 'T4' in gpu and gpu.split(',')[1].strip()=='7.5','select T4')
        for name,cmd in [('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake_version',['cmake','--version']),('lscpu',['lscpu'])]:run(name,cmd)
        if status['reused_build']:
            previous=root/'artifacts/f10_t03a_logs';old=v.read(previous/'run_status.json');v.require(old['task']=='F10-T03A' and old['status']=='failed' and old['bundle_manifest_sha256']==v.file_sha(mf),'original failed run identity')
            v.require(all(any(x['name']==name and x['exit_code']==0 for x in old['commands']) for name in ('configure','build','ctest','python')),'previous build incomplete')
            for name in ('run_status.json','formal.txt','build.txt','ctest.txt','python.txt','failure.txt'):
                shutil.copyfile(previous/name,logs/('original_'+name))
        else:
            run('configure',['cmake','-S','.','-B',build,'-DCMAKE_BUILD_TYPE=Release','-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']);run('build',['cmake','--build',build,'--parallel','2'])
        for name in ('CMakeCache.txt','compile_commands.json','cuda_batch_scaled.cu'):shutil.copyfile(build/name,logs/name)
        cfg=v.metadata(build)['cmake'];v.require(cfg['CMAKE_BUILD_TYPE']=='Release' and cfg['USE_CUDA']=='ON','build configuration')
        original=(root/'src/inference/cuda_batch.cu').read_text(encoding='utf-8');expected=original.replace('if(bytes_>default_max_weight_bytes)','if(bytes_>4ULL*1024*1024*1024)').replace('make_cuda_batch(','make_cuda_batch_scaled(');v.require((build/'cuda_batch_scaled.cu').read_text(encoding='utf-8')==expected,'scaled derivation')
        status['executable_sha256']=v.file_sha(v.exe(build))
        # Recheck tests in this environment, even when reusing the build.
        run('ctest',['ctest','--test-dir',build,'--output-on-failure']);run('python',[sys.executable,'-m','unittest','discover','-s','tests/unit','-p','test_*.py','-v'],dict(os.environ,DATA_BPE_CODEC=str(build/'data_bpe_codec')))
        def capture_then_audit(report,blob,build_dir=None):
            # Save before calling the unchanged strict audit, even if it fails.
            (logs/'raw_report.json').write_text(json.dumps(report,separators=(',',':'))+'\n',encoding='utf-8')
            (logs/'raw_capture.fp32').write_bytes(blob)
            diagnostic=diagnose(v,report,blob)
            (logs/'comparison_diagnostic.json').write_text(json.dumps(diagnostic,indent=2)+'\n',encoding='utf-8')
            return original_audit(report,blob,build_dir)
        v.audit=capture_then_audit
        a=SimpleNamespace(build_dir=build,mode='formal',torch_cpu=False,allow_missing_local=False,out=logs/'F10_T03A_sampled_colab.json',capture=logs/'F10_T03A_sampled_colab.fp32')
        summary=v.run(a);v.audit=original_audit;v.require(original_audit(v.read(a.out),a.capture.read_bytes(),build)==summary,'second audit')
        status['status']='pass';print('PASS: original strict audit, unchanged tolerance',flush=True)
    except Exception as e:
        status['failure']=str(e);(logs/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');traceback.print_exc();raise
    finally:
        v.audit=original_audit
        (logs/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(mf,mf.name);z.write(Path(__file__).resolve(),'diagnose_sampled_colab.py')
            for f in sorted(logs.iterdir()):z.write(f,f.name)
        print('EVIDENCE:',out,flush=True)

if __name__=='__main__':main()
