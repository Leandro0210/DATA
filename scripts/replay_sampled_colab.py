"""F10-T03A: audit natural trajectories, then replay DATA token inputs in Torch GPU.
No performance timings from replay; original timing and sampling decisions are preserved.
"""
import argparse, hashlib, json, os, sys, tempfile, traceback, zipfile
from pathlib import Path


def unpack_evidence(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError('invalid evidence archive')
        return (json.loads(z.read('raw_report.json')), z.read('raw_capture.fp32'),
                json.loads(z.read('COLAB_BUNDLE_MANIFEST.json')), json.loads(z.read('run_status.json')))


def audit_natural(v, report, blob, build=None):
    import numpy as np
    need=v.require
    need(report['task']=='F10-T03A' and report['timing']==v.TIMING and report['mode']=='formal' and not report['missing'],'formal identity')
    need(report['source_sha256_lf']==v.source_pins() and report['capture_sha256']==v.sha(blob),'source/capture hashes')
    need(report['environment']['cmake']['CMAKE_BUILD_TYPE']=='Release' and report['environment']['cmake']['USE_CUDA']=='ON','build configuration')
    if build is not None:need(v.file_sha(v.exe(build))==report['executable_sha256'],'executable hash')
    cases=v.plan('formal',report['torch_cpu']);need(len(cases)==len(report['cases'])==6,'case count')
    offset=0;models={};groups=[];events=[];target=None;decisions=measured=warm=checked=deferred=0
    for c,a in zip(cases,report['cases']):
        ctrl=v.control(c);b=c['batch'];need(a['control']==c and a['input_sha256']==v.sha(v.input_text(ctrl).encode('ascii')) and len(a['backends'])==len(c['labels']),'case control')
        if c['model'] not in models:models[c['model']]=v.model_pin(c,True)
        need(a['weights']==models[c['model']],'weights')
        size=sum(1+bool(k['initial']) for k in ctrl['rounds'])*b*1024*4
        refraw=blob[offset:offset+size];ref=np.frombuffer(refraw,dtype='<f4').reshape(-1,b,1024);refrows=a['backends'][0]['rows']
        for label,x in zip(c['labels'],a['backends']):
            raw=blob[offset:offset+size];offset+=size;need(x['label']==label and len(raw)==size and v.sha(raw)==x['capture_sha256'],'capture hash')
            s=v.verify_case(c,ctrl,x['rows'],raw);arr=np.frombuffer(raw,dtype='<f4').reshape(-1,b,1024)
            if label.startswith('Torch'):
                env=x['torch_environment'];need(env['device']==('cuda' if label=='Torch-GPU' else 'cpu') and env['threads']==2 and env['precision']=='highest' and not env['tf32'] and not env['cudnn_tf32'] and env['math_sdp'] and not env['flash_sdp'] and not env['mem_efficient_sdp'],'Torch environment')
            same=[True]*b;mask=[];stage=0
            for i,(row,rr,k) in enumerate(zip(x['rows'],refrows,ctrl['rounds'])):
                if k['initial']:
                    same=[True]*b;mask.extend(same);stage+=1
                if c['kind']=='decode':same=[ok and q==p for ok,q,p in zip(same,row['input_ids'],rr['input_ids'])]
                mask.extend(same)
                for slot,ok in enumerate(same):
                    if ok and row['sampled_ids'][slot]!=rr['sampled_ids'][slot]:
                        # Only a same-history selection discrepancy may initiate divergence.
                        d=v.probabilities(ref[stage,slot],1.,0,.9);e=v.probabilities(arr[stage,slot],1.,0,.9)
                        u=k['uniform'][slot];need(v.select(d,u)==rr['sampled_ids'][slot] and v.select(e,u)==row['sampled_ids'][slot],'independent selection')
                        events.append(dict(case=c['id'],backend=label,round=i,slot=slot,uniform=u,reference_id=rr['sampled_ids'][slot],actual_id=row['sampled_ids'][slot]))
                stage+=1
            need(stage==len(arr),'stage count');m=np.asarray(mask,dtype=bool);ar=arr.reshape(-1,1024)[m];re=ref.reshape(-1,1024)[m]
            e,f=v.compare_capture(ar.tobytes(),re.tobytes(),1024)
            n=int(ar.size);skip=int(arr.size-n);checked+=n;deferred+=skip
            decisions+=s['decisions'];measured+=c['runs'];warm+=c['warmup']
            groups.append(dict(case=c['id'],backend=label,checked_logits=n,deferred_logits=skip,max_abs=e,max_tolerance_fraction=f,**s))
            if c['id']=='S2-B16' and label=='Torch-GPU':target=(c,ctrl,refraw,refrows,a['weights'],x['torch_environment'])
    need(offset==len(blob) and (measured,warm,decisions,checked,deferred)==(220,44,3070,3132416,11264),'formal counts')
    need(events==[dict(case='S2-B16',backend='Torch-GPU',round=0,slot=4,uniform=0.9771986135744078,reference_id=589,actual_id=903)],'unexpected divergence; investigate rather than waive')
    need(target is not None,'replay target missing')
    return dict(groups=groups,measured=measured,warmup=warm,decisions=decisions,checked_logits=checked,deferred_logits=deferred,events=events,max_abs=max(g['max_abs'] for g in groups)),target


def replay(v,c,ctrl,refrows,weights_path,device='cuda'):
    import torch
    from torch_fp32_reference import TorchCache,configure_torch
    from torch_sampled_worker import pick
    configure_torch();b=c['batch'];m=TorchCache(weights_path,c['config'],device).eval();cache=m.new_cache(b)
    prompt=torch.tensor(ctrl['prompts'],device=device,dtype=torch.long);n=prompt.shape[1];chunks=[];rows=[]
    def capture(x):chunks.append(x.detach().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes())
    with torch.inference_mode():
        first=torch.cat([m(prompt[s:s+1],tuple(tuple(t[s:s+1] for t in layer) for layer in cache),0) for s in range(b)],dim=0);capture(first)
        for i,(k,rr) in enumerate(zip(ctrl['rounds'],refrows)):
            ids=torch.tensor(rr['input_ids'],device=device,dtype=torch.long);x=m(ids[:,None],cache,n+i);capture(x)
            chosen=pick(x,torch.tensor(k['uniform'],device=device,dtype=torch.float64)).cpu().tolist()
            rows.append(dict(round=i,context=n+i+1,input_ids=list(rr['input_ids']),sampled_ids=chosen))
    return b''.join(chunks),rows,dict(device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',version=str(torch.__version__),threads=torch.get_num_threads(),precision=torch.get_float32_matmul_precision(),tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,math_sdp=torch.backends.cuda.math_sdp_enabled(),flash_sdp=torch.backends.cuda.flash_sdp_enabled(),mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled())


def audit_replay(v,target,raw,rows):
    import numpy as np
    c,ctrl,refraw,refrows,_,_=target;b=c['batch'];need=v.require
    need(len(raw)==len(refraw) and len(rows)==len(refrows),'replay shape')
    e,f=v.compare_capture(raw,refraw,1024);arr=np.frombuffer(raw,dtype='<f4').reshape(-1,b,1024)
    need(len(arr)==len(rows)+1,'replay stages');decisions=0;different=[]
    for i,(row,rr,k) in enumerate(zip(rows,refrows,ctrl['rounds'])):
        need(row['round']==i and row['context']==rr['context'] and row['input_ids']==rr['input_ids'],'forced inputs')
        expected=[v.select(v.probabilities(xs,1.,0,.9),u) for xs,u in zip(arr[i+1],k['uniform'])]
        need(expected==row['sampled_ids'],'replay sample independently verified');decisions+=b
        for s,(p,q) in enumerate(zip(expected,rr['sampled_ids'])):
            if p!=q:different.append(dict(round=i,slot=s,reference_id=q,replay_id=p))
    return dict(compared_logits=len(raw)//4,max_abs=e,max_tolerance_fraction=f,decisions=decisions,sample_differences=different,capture_sha256=v.sha(raw))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--diagnostic',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();out=a.out.resolve();assert root.is_dir() and not out.exists() and root not in out.parents
    sys.path.insert(0,str(root/'scripts'));os.chdir(root)
    import benchmark_sampled as v
    from package_sampled_colab import verify_members
    from import_references import run as verify_refs
    import subprocess
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);status=dict(task='F10-T03A',kind='same-prefix-replay',status='failed',diagnostic_sha256=v.file_sha(a.diagnostic),script_sha256=v.file_sha(Path(__file__)))
        def save(name,data):(t/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
        try:
            r,blob,m,old=unpack_evidence(a.diagnostic);v.require(m==v.read(root/'COLAB_BUNDLE_MANIFEST.json') and old['failure']=='capture tolerance' and old['executable_sha256']==r['executable_sha256'],'diagnostic identity');verify_members(m['files']);v.prior();verify_refs(verify_only=True)
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader'],text=True);(t/'gpu.txt').write_text(gpu);v.require('T4' in gpu and gpu.split(',')[1].strip()=='7.5','T4 required')
            build=root/'build-cuda';summary,target=audit_natural(v,r,blob,build if v.exe(build).is_file() else None);save('natural_audit.json',summary);print('PASS: 3070 natural sampling decisions; 3132416 equal-history logits; 11264 deferred to replay',flush=True)
            c,ctrl,refraw,refrows,pin,old_env=target;wp=t/'weights.bin';v.require(v.model_pin(c,True,wp)==pin,'replay weights');print('RUN: Torch-GPU S2-B16 forced DATA inputs; no timing claims',flush=True)
            raw,rows,env=replay(v,c,ctrl,refrows,wp);(t/'replay_capture.fp32').write_bytes(raw);save('replay_rows.json',rows);save('torch_environment.json',env)
            v.require(all(env[k]==old_env[k] for k in ('device','version','threads','precision','tf32','cudnn_tf32','math_sdp','flash_sdp','mem_efficient_sdp')),'Torch environment changed')
            replay_summary=audit_replay(v,target,raw,rows);v.require(replay_summary['compared_logits']==212992 and replay_summary['decisions']==192,'replay counts');save('replay_audit.json',replay_summary)
            status['status']='pass';print('PASS: 212992 replay logits, all argmax; max abs',replay_summary['max_abs'],flush=True)
        except Exception as e:
            status['failure']=str(e);(t/'failure.txt').write_text(traceback.format_exc());traceback.print_exc();raise
        finally:
            save('run_status.json',status)
            with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
                z.write(Path(__file__).resolve(),'replay_sampled_colab.py')
                for f in sorted(t.iterdir()):
                    if f.name!='weights.bin':z.write(f,f.name)
            print('EVIDENCE:',out,flush=True)

if __name__=='__main__':main()
