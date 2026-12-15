"""Final delivery restoration and execution, without retiming accepted historical tables."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath

BASE='21d017e4257160de972fb171fc58a2de73b17622'
PIN='docs/evidence/F10_T04BFinal_validation.json'
PIN_SHA='6c7fe375f15db482b0af94d24ddffabc46485a724887bc75d22ebedbcd546eb7'
REPO='https://github.com/Leandro0210/DATA.git'
MANIFEST='F11_BUNDLE_MANIFEST.json'

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(j): return json.dumps(j,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def safe(n):
    p=PurePosixPath(n)
    return bool(n) and '\\' not in n and ':' not in n and not p.is_absolute() and p.as_posix()==n and all(x not in ('','.','..') for x in p.parts)
def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True,encoding='utf-8').strip()
def pins(root):
    j=read(root/PIN);require(j['status']=='PASS' and sha(canon(j))==PIN_SHA,'F10 acceptance pin')
    p=j['bundle_members_sha256'];require(len(p)==344 and all(safe(n) for n in p),'344 frozen inputs');return p

def exact(root,n,h):
    require(safe(n),'unsafe path');p=root/n
    require(p.is_file() and not p.is_symlink() and root in p.resolve().parents,'missing or unsafe '+n)
    b=p.read_bytes()
    if sha(b)==h:return b,False
    require(not n.startswith(('artifacts/','reference/upstream/','models/','data/')),'binary/data drift '+n)
    b.decode('utf-8');lf=b.replace(b'\r\n',b'\n')
    for candidate in (lf,lf.replace(b'\n',b'\r\n')):
        if sha(candidate)==h:return candidate,True
    raise ValueError('frozen input drift '+n)

def verify_archive(z):
    names=z.namelist();require(len(names)==len(set(names)) and all(safe(n) for n in names),'unsafe/duplicate member')
    m=json.loads(z.read(MANIFEST));f=m['files'];require(m['schema']==1 and m['source_commit']==BASE and m['acceptance_sha256']==PIN_SHA and m['frozen_count']==344,'bundle identity')
    require(set(names)==set(f)|{MANIFEST} and all(n.startswith(('mirror/','assets/')) for n in f),'bundle inventory')
    require(all(sha(z.read(n))==h for n,h in f.items()) and z.testzip() is None,'bundle hashes')
    require('mirror/HEAD' in f and 'mirror/config' in f and 'mirror/shallow' in f,'shallow mirror missing')
    return m

def pack(root,out):
    require(git(root,'rev-parse','HEAD')==BASE and git(root,'rev-parse','main')==BASE,'start F11 from merged PR41')
    require(git(root,'branch','--show-current')=='feature/final-delivery','wrong branch')
    require(root not in out.parents and not out.exists(),'fresh output outside repository')
    p=pins(root);tracked=set(git(root,'ls-tree','-r','--name-only',BASE).splitlines());missing={};equiv=0
    for n,h in p.items():
        b,e=exact(root,n,h);equiv+=e
        if n not in tracked:missing[n]=b
    tracked_pins=sorted(set(p)&tracked)
    require(subprocess.run(['git','-C',str(root),'diff','--quiet',BASE,'--',*tracked_pins]).returncode==0,'tracked frozen input changed')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='data_f11_') as td:
        mirror=Path(td)/'mirror.git'
        # A real, shallow Git mirror at the exact accepted commit, no credentials.
        subprocess.run(['git','clone','--bare','--depth=1','--no-local','--branch','main',str(root),str(mirror)],check=True)
        require(git(mirror,'rev-parse','HEAD')==BASE,'mirror commit')
        subprocess.run(['git','-C',str(mirror),'config','--remove-section','remote.origin'],check=True)
        subprocess.run(['git','-C',str(mirror),'fsck','--full'],check=True)
        try:
            f={}
            with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                def add(n,b):f[n]=sha(b);z.writestr(n,b)
                for n,b in sorted(missing.items()):add('assets/'+n,b)
                for path in sorted(mirror.rglob('*')):
                    if path.is_file():
                        n=path.relative_to(mirror).as_posix()
                        if n in ('HEAD','config','shallow','packed-refs') or n.startswith(('objects/','refs/')):add('mirror/'+n,path.read_bytes())
                z.writestr(MANIFEST,json.dumps(dict(schema=1,source_commit=BASE,repository=REPO,acceptance_sha256=PIN_SHA,frozen_count=344,external_assets=sorted(missing),files=f),indent=2)+'\n')
            with zipfile.ZipFile(out) as z:verify_archive(z)
        except Exception:out.unlink(missing_ok=True);raise
    print(f'PASS: 344/344 frozen inputs; {equiv} newline-equivalent; {len(missing)} external assets; exact shallow Git mirror: {out}',flush=True)

def restore(bundle,root):
    require(not root.exists(),'fresh destination required')
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='data_f11_restore_',dir=root.parent) as td:
        tmp=Path(td);mirror=tmp/'mirror'
        with zipfile.ZipFile(bundle) as z:
            m=verify_archive(z)
            for n in m['files']:
                p=tmp/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
            # ZIP stores files only: recreate Git's empty directory skeleton.
            for n in ('refs/heads','refs/tags','objects/info','objects/pack'):
                (mirror/n).mkdir(parents=True,exist_ok=True)
            subprocess.run(['git','-C',str(mirror),'fsck','--full'],check=True)
            require(git(mirror,'rev-parse','HEAD')==BASE,'mirror commit')
            subprocess.run(['git','clone','--depth=1','--no-local','--branch','main',str(mirror),str(root)],check=True)
            require(git(root,'rev-parse','HEAD')==BASE,'clone commit')
            p=pins(root);require(set(m['external_assets'])=={n.removeprefix('assets/') for n in m['files'] if n.startswith('assets/')},'external asset list')
            for n in m['external_assets']:
                require(n in p and not (root/n).exists(),'asset not absent or not pinned '+n)
                b=(tmp/'assets'/n).read_bytes();require(sha(b)==p[n],'asset pin '+n)
                target=root/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
            subprocess.run(['git','-C',str(root),'remote','set-url','origin',REPO],check=True)
            require(not git(root,'status','--porcelain','--untracked-files=no'),'tracked files modified')
            eq=sum(exact(root,n,h)[1] for n,h in p.items())
    print(f'PASS: cloned exact PR41 commit {BASE}; 344/344 inputs ({eq} newline-equivalent)',flush=True)

def record_command(root,out,name,cmd,env,timeout=1800):
    print('RUN:',name,flush=True);path=out/(name+'.log')
    with path.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen(list(map(str,cmd)),cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
        try:code=proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:proc.kill();proc.wait();raise
    print(path.read_text(encoding='utf-8',errors='replace')[-4500:],flush=True)
    require(code==0,name+' failed; see '+str(path));return path

def greedy50(root,build,out):
    sys.path.insert(0,str(root/'scripts'))
    import torch, numpy as np
    from torch_fp32_reference import TorchCache,configure_torch
    from verify_generation import read_merges,encode,expansions,decode,args,invoke
    configure_torch();art=root/'artifacts/inference/f03_base_v1/trained';weights=art/'weights.bin';cfg=read(art/'config.json');mp=root/'models/bpe/cpu_seq/merges.tsv';merges=read_merges(mp);exp=expansions(merges)
    model=TorchCache(weights,cfg,'cuda').eval();prompts=[read(art/'generation.json')['prompt'],'Fútbol en Bolivia','La Copa del Mundo'];summary=[];captures=[]
    with torch.inference_mode():
        for raw in prompts:
            ids=encode(raw.encode(),merges);require(len(ids)+49<=cfg['context'],'context for 50 greedy')
            cache=model.new_cache(1);device='cuda';x=torch.tensor([ids],dtype=torch.long,device=device);logits=model(x,cache,0);ref=[];chosen=[]
            for i in range(50):
                row=logits.reshape(-1).cpu().tolist();require(len(row)==1024 and np.isfinite(row).all(),'Torch logits');t=int(np.argmax(row));ref.append(row);chosen.append(t)
                if i<49:logits=model(torch.tensor([[t]],device=device),cache,len(ids)+i)
            ref=np.asarray(ref,dtype=np.float64)
            for backend in ('cpu-seq','cpu-mt','cuda-naive','cuda-opt'):
                result=invoke(args(build/'data_generate',weights,mp,backend,raw.encode(),50,(0.,0,1.)))
                generated=result['generated_ids'];arr=np.asarray(result['logits'],dtype=np.float64)
                require(result['prompt_ids']==ids and len(generated)==50 and arr.shape==(50,1024) and np.isfinite(arr).all(),'DATA 50-token shape')
                require(np.argmax(arr,axis=1).tolist()==generated and decode(generated,exp).hex()==result['continuation_hex'],'DATA greedy and decode')
                first=next((i for i,(a,b) in enumerate(zip(generated,chosen)) if a!=b),None);n=50 if first is None else first+1
                err=np.abs(arr[:n]-ref[:n]);frac=float((err/(.001+.0001*np.abs(ref[:n]))).max());require(frac<=1,'same-prefix logit tolerance')
                near=None
                if first is not None:
                    a,b=generated[first],chosen[first];near={'step':first,'DATA_id':a,'Torch_id':b,'DATA_margin':float(arr[first,a]-arr[first,b]),'Torch_margin':float(ref[first,b]-ref[first,a])}
                row=dict(prompt=raw,backend=backend,generated=50,matching_tokens=50 if first is None else first,compared_logits=n*1024,max_abs=float(err.max()),max_tolerance_fraction=frac,first_difference=near)
                summary.append(row);captures.append(dict(prompt=raw,backend=backend,result=result,torch_ids=chosen,torch_logits=ref.tolist()));print('GREEDY50:',json.dumps(row,ensure_ascii=False),flush=True)
    report=dict(status='PASS' if all(r['first_difference'] is None for r in summary) else 'PARTIAL',scope='Three short prompts, trained FP32 weights, greedy 50; same-prefix logits only; no timing.',rows=summary)
    (out/'greedy50_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');(out/'greedy50_raw.json').write_text(json.dumps(captures,ensure_ascii=False),encoding='utf-8')
    print('GREEDY50 STATUS:',report['status'],flush=True)

def demo(root,build,out):
    """Real concurrent server runs, print live per completed wave (not per token)."""
    import statistics,time
    prompts=['La selección boliviana de fútbol','La selección boliviana de fútbol','Fútbol\nBolivia 🇧🇴']
    weights=root/'artifacts/inference/f03_base_v1/trained/weights.bin';merges=root/'models/bpe/cpu_seq/merges.tsv';reports=[]
    for c in (1,4,16):
        cmd=[str(build/'data_concurrent_benchmark'),'server',str(weights),str(merges),'cuda-batch',str(c),'continuous','1','1']
        print(f'LIVE: starting {c} concurrent clients (4 slots)',flush=True)
        p=subprocess.run(cmd,cwd=root,capture_output=True,text=True,check=True,timeout=180)
        r=json.loads(p.stdout);require(r['closed'] and len(r['rounds'])==2,'demo server close');wave=r['rounds'][1];m=wave['metrics'];rows=wave['rows'];require(len(rows)==6*c and m['accepted']==m['succeeded']==6*c and m['generated_tokens']==44*c and not any(m[k] for k in ('failed','rejected','active','queued')),'demo conservation');require(sum(i*x for i,x in enumerate(m['decode_histogram']))==44*c-6*c,'demo histogram')
        for row in rows[:min(c+2,len(rows))]:
            text=bytes.fromhex(row['continuation_hex']).decode('utf-8',errors='replace')
            print(f"  client {row['client']} request {row['request']} | prompt: {prompts[row['case']]!r} | output: {text!r} | TTFT={row['ttft_ns']/1e6:.2f} ms",flush=True)
        t=44*c*1e9/wave['elapsed_ns'];lat=sorted(row['client_ns']/1e6 for row in rows);p95=lat[int(.95*(len(lat)-1))];print(f'LIVE: {c} clients | {t:.1f} tokens/s | p50={statistics.median(lat):.2f} ms | p95(lower)={p95:.2f} ms | peak={m["peak_active_cumulative"]} | cache={m["cache_bytes"]} B | histogram={m["decode_histogram"]}',flush=True)
        reports.append(r)
    (out/'demo_live.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print('PASS: live concurrent server demo; diagnostic waves, not formal benchmark medians',flush=True)

def run(root,out):
    require(git(root,'rev-parse','HEAD')==BASE,'incorrect restored base');require(not out.exists() and root not in out.parents,'fresh evidence directory outside repository');out.mkdir(parents=True)
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='true',CUDAARCHS='75',CMAKE_BUILD_PARALLEL_LEVEL='2',PYTHON=sys.executable)
    status={'source_commit':BASE,'status':'FAIL','stages':{},'scope':'New tests, greedy correctness and demo only; historical measurements reproduced by evidence audit, not retimed.'}
    def step(name,cmd,timeout=1800):
        record_command(root,out,name,cmd,env,timeout);status['stages'][name]='PASS'
    try:
        for n,h in pins(root).items():exact(root,n,h)
        status['stages']['restore_344']='PASS'
        step('gpu',['nvidia-smi','--query-gpu=name,compute_cap,memory.total,driver_version','--format=csv,noheader']);require('Tesla T4, 7.5' in (out/'gpu.log').read_text(),'T4 SM75 required')
        for name,cmd in [('nvcc',['nvcc','--version']),('gcc',['g++','--version']),('cmake',['cmake','--version']),('cpu',['lscpu']),('memory',['free','-h']),('versions',[sys.executable,'-c','import torch,tokenizers,numpy;print(torch.__version__,torch.version.cuda,tokenizers.__version__,numpy.__version__)'])]:step(name,cmd)
        step('archive_final',[sys.executable,'-X','utf8','scripts/audit_f10_final_closure.py','--repo']);step('archive_scoreboard',[sys.executable,'-X','utf8','scripts/consolidate_experiments.py','--verify']);step('regenerate_scoreboard',[sys.executable,'-X','utf8','scripts/consolidate_experiments.py','--out',out/'tables/f10_t04']);shutil.copytree(root/'docs/results/f10_t04_final',out/'tables/f10_t04_final')
        step('build_cpu_cuda',['bash','run_all_tests.sh','--cuda'],3600)
        step('python_tests',[sys.executable,'-X','utf8','-m','unittest','discover','-s','tests/unit','-v'],1800)
        build=root/'build-cuda'
        # Separate processes so the notebook records stdout and errors for each stage.
        script=Path(__file__).resolve();step('greedy50',[sys.executable,'-u',script,'greedy','--root',root,'--out',out],1200);status['stages']['greedy50']=read(out/'greedy50_summary.json')['status']
        step('demo',[sys.executable,'-u',script,'demo','--root',root,'--out',out],600)
        status['status']='PASS' if status['stages']['greedy50']=='PASS' else 'PARTIAL'
    finally:
        (out/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
        manifest={p.relative_to(out).as_posix():sha(p.read_bytes()) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='evidence_manifest.json'}
        (out/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');archive=out.with_suffix('.zip');require(not archive.exists(),'fresh evidence archive')
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
        with zipfile.ZipFile(archive) as z:require(z.testzip() is None and set(z.namelist())==set(manifest)|{'evidence_manifest.json'} and all(sha(z.read(n))==h for n,h in manifest.items()),'evidence integrity')
        print('EVIDENCE:',archive,flush=True)
    print('F11 reproduction:',status['status'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pack','restore','run','greedy','demo'));p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--out',type=Path);p.add_argument('--bundle',type=Path);a=p.parse_args();root=a.root.resolve();out=a.out.resolve() if a.out else None
    if a.mode=='pack':require(out is not None,'--out required');pack(root,out)
    elif a.mode=='restore':require(a.bundle is not None,'--bundle required');restore(a.bundle.resolve(),root)
    elif a.mode=='run':require(out is not None,'--out required');run(root,out)
    elif a.mode=='greedy':greedy50(root,root/'build-cuda',out)
    else:demo(root,root/'build-cuda',out)
if __name__=='__main__':main()
