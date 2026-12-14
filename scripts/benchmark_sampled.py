"""F10-T03A: sampled decode S1/S2 and isolated top-p S5; fixed uniforms, raw logits and IDs."""
import argparse,csv,io,json,math,platform,random,struct,subprocess,sys,tempfile
from pathlib import Path
from benchmark_scaling import ROOT,config,weights,cache_bytes,read,require,file_sha,sha,stats,metadata
from benchmark_unified import ARTIFACTS
from benchmark_cuda_opt_inference import compare_capture
from verify_sampling import probabilities,select,uniforms
PIN='docs/evidence/F10_T02_validation.json';MARKER=b'\n# F10-T03A:'
SOURCES=('CMakeLists.txt','src/inference/sampled_benchmark.cpp','scripts/benchmark_sampled.py','scripts/torch_sampled_worker.py','tests/unit/test_sampled_benchmark.py')
TIMING='FP32 decode plus top-p=.9, T=1, k=0; exact independent reset for S1; successive near-capacity trajectory S2; host-ready logits and sampled IDs; prompt prefill and supplied RNG outside interval; C++ host sampling, Torch vectorized FP64 sampling on backend device; S5 input logits already resident on respective device'
def prior(allow=False):
    pins=read(ROOT/PIN)['bundle_members_sha256'];require(len(pins)==298,'prior count');missing=[]
    for n,h in pins.items():
        p=ROOT/n;require(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
        if not p.is_file():
            require(allow and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
        raw=p.read_bytes()
        if n=='CMakeLists.txt':
            raw=raw.replace(b'\r\n',b'\n');require(raw.count(MARKER)==1,'CMake marker');raw=raw.split(MARKER,1)[0]
        if sha(raw)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in raw,'binary drift '+n)
        lf=raw.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior drift '+n)
    print(f'PASS: {298-len(missing)}/298 prior members, CMake prefix preserved; {len(missing)} missing',flush=True);return missing

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}
def plan(mode,torch_cpu=False):
    require(mode in ('smoke','formal'),'mode');warm,runs=(1,2) if mode=='smoke' else (2,10);out=[]
    def add(id,kind,model,cfg,b,target,policy,labels):out.append(dict(id=id,kind=kind,model=model,config=cfg,batch=b,target=target,policy=policy,labels=labels,warmup=warm,runs=runs))
    cpu=['CPU-seq','CPU-MT2']+(['Torch-CPU'] if torch_cpu else []);gpu=['CUDA-batch','Torch-GPU']
    if mode=='smoke':
        cfg=config(32,2,32,8);add('tiny-exact','decode','tiny',cfg,1,32,'exact',cpu);add('tiny-trajectory','decode','tiny',cfg,4,32,'trajectory',['CPU-seq']+(['Torch-CPU'] if torch_cpu else []))
    else:
        cfg=read(ARTIFACTS/'trained/config.json')
        for n in (32,256):add(f'S1-C{n}','decode','trained',cfg,1,n,'exact',['CPU-seq','CPU-MT2','CUDA-naive','CUDA-batch','Torch-CPU','Torch-GPU'])
        cfg=config(1024,12,2048,0)
        for b in (1,16):add(f'S2-B{b}','decode','d1024',cfg,b,2048,'trajectory',gpu)
    for b in (1,64):add(f'S5-B{b}','sample',None,None,b,0,'isolated',['CPU-seq']+(['Torch-CPU'] if torch_cpu or mode=='formal' else [])+(['Torch-GPU'] if mode=='formal' else []))
    return out

def control(c):
    b=c['batch'];total=c['warmup']+c['runs'];rng=random.Random(1337);u=iter(uniforms(1337,2*b*total+2*b));rounds=[];prompts=[]
    if c['kind']=='decode':
        n=c['target']-(1 if c['policy']=='exact' else total);prompts=[[rng.randrange(1024) for _ in range(n)] for _ in range(b)]
    for r in range(total):
        initial=[next(u) for _ in range(b)] if c['kind']=='decode' and (r==0 or c['policy']=='exact') else []
        logits=[[rng.randrange(-4096,4097)/1024 for _ in range(1024)] for _ in range(b)] if c['kind']=='sample' else []
        rounds.append(dict(initial=initial,logits=logits,uniform=[next(u) for _ in range(b)]))
    return dict(prompts=prompts,rounds=rounds)

def input_text(ctrl):
    lines=[' '.join(map(str,p)) for p in ctrl['prompts']]
    for r in ctrl['rounds']:
        if r['initial']:lines.append(' '.join(map(str,r['initial'])))
        lines.extend(' '.join(map(str,x)) for x in r['logits']);lines.append(' '.join(map(str,r['uniform'])))
    return '\n'.join(lines)+'\n'
def model_pin(c,fast=False,path=None):
    if c['kind']=='sample':return None
    if c['model']=='trained':
        p=ARTIFACTS/'trained/weights.bin';return dict(sha256=file_sha(p),bytes=p.stat().st_size,parameters=(p.stat().st_size-36)//4)
    return weights(c['config'],path,fast)
def exe(build):return build/('data_sampled_benchmark.exe' if platform.system()=='Windows' else 'data_sampled_benchmark')
def parse(text):
    out=[]
    for row in csv.DictReader(io.StringIO(text)):
        out.append({k:([int(i) for i in v.split('|')] if v else []) if k.endswith('_ids') else int(v) for k,v in row.items()})
    return out

def verify_case(c,ctrl,rows,raw):
    b=c['batch'];total=c['warmup']+c['runs'];v=1024;size=4*v*b;offset=0;next_ids=[];decisions=0;ms=[]
    def consume():
        nonlocal offset
        buf=raw[offset:offset+size];require(len(buf)==size,'short capture');offset+=size;xs=struct.unpack(f'<{b*v}f',buf);require(all(map(math.isfinite,xs)),'nonfinite logits');return [xs[s*v:(s+1)*v] for s in range(b)]
    def sample(x,u):return [select(probabilities(y,1.,0,.9),t) for y,t in zip(x,u)]
    require(len(rows)==total,'round count')
    for i,(r,k) in enumerate(zip(rows,ctrl['rounds'])):
        if k['initial']:next_ids=sample(consume(),k['initial']);decisions+=b
        x=consume()
        if c['kind']=='sample':require(x==[tuple(y) for y in k['logits']],'S5 logits drift')
        expected=sample(x,k['uniform']);decisions+=b
        context=0 if c['kind']=='sample' else c['target'] if c['policy']=='exact' else c['target']-total+i+1
        cache=0 if c['kind']=='sample' else cache_bytes(c['config'],b)
        require(set(r)=={'round','warmup','context','elapsed_ns','cache_bytes','input_ids','sampled_ids'} and r['round']==i and r['warmup']==int(i<c['warmup']) and r['context']==context and r['cache_bytes']==cache and type(r['elapsed_ns']) is int and r['elapsed_ns']>0,'row identity')
        require(r['input_ids']==(next_ids if c['kind']=='decode' else []) and r['sampled_ids']==expected,'independent sample or trajectory mismatch')
        next_ids=expected
        if i>=c['warmup']:ms.append(r['elapsed_ns']/1e6)
    require(offset==len(raw),'trailing capture');return dict(latency_ms=stats(ms),tokens_s=stats([1000*b/t for t in ms]),decisions=decisions)

def audit(r,blob,build=None):
    require(r['task']=='F10-T03A' and r['timing']==TIMING and r['source_sha256_lf']==source_pins() and r['capture_sha256']==sha(blob),'report identity');mode=r['mode'];cases=plan(mode,r['torch_cpu']);require(len(cases)==len(r['cases']),'case count');require(r['environment']['cmake']['CMAKE_BUILD_TYPE']=='Release' and (mode!='formal' or r['environment']['cmake']['USE_CUDA']=='ON' and not r['missing']),'build config')
    if build:require(file_sha(exe(build))==r['executable_sha256'],'executable hash')
    groups=[];offset=0;models={};measured=warm=decisions=0
    for c,a in zip(cases,r['cases']):
        ctrl=control(c);require(a['control']==c and a['input_sha256']==sha(input_text(ctrl).encode('ascii')) and len(a['backends'])==len(c['labels']),'case control')
        if c['model'] not in models:models[c['model']]=model_pin(c,mode=='formal')
        require(a['weights']==models[c['model']],'weights')
        count=sum(1+bool(x['initial']) for x in ctrl['rounds'])*c['batch']*1024;size=4*count;ref=blob[offset:offset+size];refrows=a['backends'][0]['rows']
        for label,v in zip(c['labels'],a['backends']):
            raw=blob[offset:offset+size];offset+=size;require(v['label']==label and len(raw)==size and sha(raw)==v['capture_sha256'],'capture hash');s=verify_case(c,ctrl,v['rows'],raw);e,f=compare_capture(raw,ref,1024)
            require([(x['input_ids'],x['sampled_ids']) for x in v['rows']]==[(x['input_ids'],x['sampled_ids']) for x in refrows],'cross-backend sample mismatch')
            if label.startswith('Torch'):
                env=v['torch_environment'];require(env['device']==('cuda' if label=='Torch-GPU' else 'cpu') and env['threads']==2 and env['precision']=='highest' and not env['tf32'] and not env['cudnn_tf32'] and env['math_sdp'] and not env['flash_sdp'] and not env['mem_efficient_sdp'],'Torch environment')
            groups.append(dict(case=c['id'],backend=label,max_abs=e,max_tolerance_fraction=f,**s));measured+=c['runs'];warm+=c['warmup'];decisions+=s['decisions']
    require(offset==len(blob),'capture size');summary=dict(groups=groups,measured=measured,warmup=warm,captured_logits=len(blob)//4,decisions=decisions,max_abs=max(g['max_abs'] for g in groups));require('summary' not in r or r['summary']==summary,'summary mismatch');return summary

def run(a):
    missing=prior(a.allow_missing_local);r=dict(task='F10-T03A',mode=a.mode,torch_cpu=a.torch_cpu,timing=TIMING,source_sha256_lf=source_pins(),environment=metadata(a.build_dir),missing=missing,executable_sha256=file_sha(exe(a.build_dir)),cases=[]);blob=bytearray()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);wp=tmp/'weights.bin';current=None
        for c in plan(a.mode,a.torch_cpu):
            if c['model']=='trained':w=ARTIFACTS/'trained/weights.bin';pin=model_pin(c)
            elif c['model'] is not None:
                if current!=c['model']:
                    wp.unlink(missing_ok=True);pin=model_pin(c,a.mode=='formal',wp);current=c['model'];generated_pin=pin
                else:pin=generated_pin
                w=wp
            else:w=wp;pin=None
            ctrl=control(c);text=input_text(ctrl);inp=tmp/'input.txt';inp.write_text(text,encoding='ascii',newline='\n');ctl=tmp/'control.json';ctl.write_text(json.dumps(dict(case=c,control=ctrl)),encoding='utf-8');cap=tmp/'trace.fp32';out=tmp/'torch.json';ac=dict(control=c,input_sha256=sha(text.encode('ascii')),weights=pin,backends=[])
            for label in c['labels']:
                print('RUN:',c['id'],label,flush=True);cap.unlink(missing_ok=True);out.unlink(missing_ok=True)
                if label.startswith('Torch'):
                    subprocess.run([sys.executable,str(ROOT/'scripts/torch_sampled_worker.py'),str(ctl),str(w),label,str(cap),str(out)],cwd=ROOT,check=True);v=read(out)
                else:
                    tail=[str(c[k]) for k in ('batch','warmup','runs')];cmd=[str(exe(a.build_dir)),'sample',*tail,str(inp),str(cap)] if c['kind']=='sample' else [str(exe(a.build_dir)),'decode',str(w),label,str(c['batch']),str(c['target']),str(c['warmup']),str(c['runs']),c['policy'],str(inp),str(cap)];p=subprocess.run(cmd,check=True,capture_output=True,text=True);v=dict(rows=parse(p.stdout))
                raw=cap.read_bytes();s=verify_case(c,ctrl,v['rows'],raw);v.update(label=label,capture_sha256=sha(raw));ac['backends'].append(v);blob.extend(raw);print('PASS:',c['id'],label,s['decisions'],'decisions',flush=True)
            r['cases'].append(ac)
    r['capture_sha256']=sha(blob);r['summary']=audit(r,blob,a.build_dir);a.out.parent.mkdir(parents=True,exist_ok=True);a.capture.write_bytes(blob);a.out.write_text(json.dumps(r,separators=(',',':'))+'\n',encoding='utf-8');return r['summary']
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--mode',choices=('smoke','formal'),default='smoke');p.add_argument('--torch-cpu',action='store_true');p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args();a.build_dir=a.build_dir.resolve()
    if a.verify_report:s=audit(read(a.verify_report),a.capture.read_bytes(),a.build_dir)
    else:require(a.out and not a.out.exists() and not a.capture.exists(),'fresh output required');s=run(a)
    for g in s['groups']:print(f"PASS: {g['case']} {g['backend']} {g['latency_ms']['median']:.4f} ms; {g['tokens_s']['median']:.2f} tokens/s")
    print(f"PASS: {s['measured']} measured + {s['warmup']} warmup; {s['captured_logits']} captured logits; {s['decisions']} independently checked sampling decisions; max abs={s['max_abs']:.9g}")
if __name__=='__main__':main()
