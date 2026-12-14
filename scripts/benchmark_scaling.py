"""F10-T02: reproducible random FP32 weights; independent prefill trials and near-capacity decode trajectories."""
import argparse,array,csv,hashlib,io,json,math,platform,random,struct,subprocess,sys,tempfile
from pathlib import Path
from export_inference import layout,header
from benchmark_cpu_inference import metadata,stats
from benchmark_cuda_opt_inference import compare_capture
from verify_tllm_loader import ROOT,require,file_sha,sha
PIN='docs/evidence/F10_T01_validation.json';MARKER=b'\n# F10-T02:'
SOURCES=('CMakeLists.txt','src/inference/scaling_benchmark.cpp','scripts/benchmark_scaling.py','scripts/torch_scaling_worker.py','tests/unit/test_scaling_benchmark.py')
TIMING='FP32 host-ready; prefill independent resets; decode one trajectory after initial per-slot prefill, 2 warmup then 10 successive steps, not independent trials; no sampling/tokenization; weights/cache setup excluded; prefill workspace first allocation warmup; no full VRAM claim'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def prior(allow_missing=False):
    pins=read(ROOT/PIN)['bundle_members_sha256'];require(len(pins)==290,'prior count');missing=[]
    for n,h in pins.items():
        p=ROOT/n;require(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
        if not p.is_file():
            require(allow_missing and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
        b=p.read_bytes()
        if n=='CMakeLists.txt':
            b=b.replace(b'\r\n',b'\n');require(b.count(MARKER)==1,'CMake marker');b=b.split(MARKER,1)[0]
        if sha(b)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in b,'binary drift '+n)
        lf=b.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior drift '+n)
    print(f'PASS: {len(pins)-len(missing)}/290 prior members, CMake prefix preserved; {len(missing)} missing',flush=True);return missing

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}
def config(d,l,c,w):return dict(vocab_size=1024,d_model=d,n_layers=l,n_heads=d//64 if d>=64 else 4,context=c,conv_width=4,window=w)
def plan(mode,cpu_torch=False):
    require(mode in ('smoke','formal'),'mode');warm,runs=(1,2) if mode=='smoke' else (2,10);out=[]
    def add(name,cfg,phase,b,n,labels):
        out.append(dict(id=f'{name}-{phase}-b{b}-n{n}',model=name,config=cfg,phase=phase,batch=b,prompt=n,warmup=warm,runs=runs,labels=list(labels)))
    if mode=='smoke':
        for win in (0,8):
            c=config(32,2,32,win);name=f'tiny-w{win}';one=['CPU-seq','CPU-MT2']+(['Torch-CPU'] if cpu_torch else []);many=['CPU-seq']+(['Torch-CPU'] if cpu_torch else [])
            add(name,c,'prefill',1,8,one);add(name,c,'decode',1,29,one);add(name,c,'decode',4,29,many)
    else:
        gpu=['CUDA-batch','Torch-GPU'];small=['CPU-seq','CPU-MT2','CUDA-naive','CUDA-batch','Torch-CPU','Torch-GPU']
        c=config(512,6,512,0);add('d512',c,'prefill',1,32,small);add('d512',c,'decode',1,500,small);add('d512',c,'decode',4,500,gpu)
        c=config(768,12,1024,0);add('d768',c,'prefill',1,512,gpu);add('d768',c,'decode',1,1012,gpu)
        for win in (0,128):
            c=config(1024,12,2048,win);name=f'd1024-w{win}'
            for n in (512,2048):add(name,c,'prefill',1,n,gpu)
            for b in (1,16):add(name,c,'decode',b,2036,gpu)
    return out

def tokens(case):
    rng=random.Random(1337);n=case['prompt']+(case['warmup']+case['runs'] if case['phase']=='decode' else 0)
    return [[rng.randrange(case['config']['vocab_size']) for _ in range(n)] for _ in range(case['batch'])]
def weight_chunks(cfg,fast=False):
    """Stable MT19937 bytes -> signed int16 -> exact FP32 * 2^-20. Bias zero, norm scale one."""
    rng=random.Random(1337);yield header(cfg)
    for name,shape in layout(cfg):
        count=math.prod(shape);constant=1.0 if name.endswith('weight') and ('ln' in name) else 0.0 if name.endswith('bias') else None
        for start in range(0,count,262144):
            n=min(262144,count-start)
            if constant is not None:yield struct.pack('<f',constant)*n;continue
            raw=rng.randbytes(n*2)
            if fast:
                import numpy as np
                yield (np.frombuffer(raw,dtype='<i2').astype('<f4')*np.float32(2**-20)).astype('<f4',copy=False).tobytes()
            else:
                a=array.array('h');a.frombytes(raw)
                if sys.byteorder!='little':a.byteswap()
                f=array.array('f',(x*2**-20 for x in a))
                if sys.byteorder!='little':f.byteswap()
                yield f.tobytes()
def weights(cfg,path=None,fast=False):
    h=hashlib.sha256();size=0;f=path.open('xb') if path else None
    try:
        for b in weight_chunks(cfg,fast):
            h.update(b);size+=len(b)
            if f:f.write(b)
    finally:
        if f:f.close()
    return dict(sha256=h.hexdigest(),bytes=size,parameters=(size-36)//4,seed=1337,algorithm='MT19937 randbytes signed LE int16 scaled by 2^-20; norm scales 1, biases 0')
def cache_bytes(c,b):return 4*c['n_layers']*c['d_model']*(2*c['context']+c['conv_width']-1)*b
def exe(build):return build/('data_scaling_benchmark.exe' if platform.system()=='Windows' else 'data_scaling_benchmark')
def parse_rows(text):
    return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(io.StringIO(text))]
def audit(r,blob,build=None):
    require(r['task']=='F10-T02' and r['schema_version']==1 and r['timing']==TIMING,'report identity');mode=r['mode'];cases=plan(mode,r['cpu_torch']);require(r['source_sha256_lf']==source_pins() and r['capture_sha256']==sha(blob),'source/capture hash');require(r['environment']['cmake']['CMAKE_BUILD_TYPE']=='Release' and (mode!='formal' or r['environment']['cmake']['USE_CUDA']=='ON' and not r['missing']),'build config')
    if build:require(file_sha(exe(build))==r['executable_sha256'],'binary hash')
    require(len(r['cases'])==len(cases),'case count');offset=0;groups=[];checked=0;measured=0;warmups=0;model_pins={}
    for actual,c in zip(r['cases'],cases):
        require(actual['control']==c and actual['token_sha256']==sha(json.dumps(tokens(c),separators=(',',':')).encode()),'case control');cfg=c['config'];name=c['model'];b=c['batch'];n=c['prompt'];warm=c['warmup'];runs=c['runs'];dec=c['phase']=='decode';v=cfg['vocab_size'];count=(warm+runs+int(dec))*b*v;size=4*count
        if name not in model_pins:model_pins[name]=weights(cfg,fast=mode=='formal')
        require(actual['weights']==model_pins[name] and len(actual['backends'])==len(c['labels']),'weight/backend pins');ref=blob[offset:offset+size];require(len(ref)==size,'capture length')
        for a,label in zip(actual['backends'],c['labels']):
            raw=blob[offset:offset+size];offset+=size;require(a['label']==label and a['capture_sha256']==sha(raw),'backend/capture');e,f=compare_capture(raw,ref,v);checked+=count
            require(len(a['rows'])==warm+runs,'round count');ms=[]
            for i,row in enumerate(a['rows']):
                require(set(row)=={'round','warmup','position','elapsed_ns','cache_bytes'} and row['round']==i and row['warmup']==int(i<warm) and row['position']==(n+i+1 if dec else n) and row['cache_bytes']==cache_bytes(cfg,b) and type(row['elapsed_ns']) is int and row['elapsed_ns']>0,'row identity')
                if i>=warm:ms.append(row['elapsed_ns']/1e6)
            if not dec:
                require(all(raw[i*4*v:(i+1)*4*v]==raw[:4*v] for i in range(warm+runs)),'prefill repeat drift')
            if label.startswith('Torch'):
                env=a['torch_environment'];require(env['device']==('cuda' if label=='Torch-GPU' else 'cpu') and env['threads']==2 and env['precision']=='highest' and not env['tf32'] and not env['cudnn_tf32'] and env['math_sdp'] and not env['flash_sdp'] and not env['mem_efficient_sdp'],'Torch environment')
            measured+=runs;warmups+=warm;groups.append(dict(case=c['id'],backend=label,latency_ms=stats(ms),tokens_s=stats([1000*(b if dec else n)/t for t in ms]),max_abs=e,max_tolerance_fraction=f,cache_bytes=cache_bytes(cfg,b)))
    require(offset==len(blob),'extra capture bytes');s=dict(groups=groups,models=model_pins,measured=measured,warmup=warmups,captured_logits=len(blob)//4,compared_logits=checked,max_abs=max(g['max_abs'] for g in groups))
    if 'summary' in r:require(r['summary']==s,'summary mismatch')
    return s

def run(a):
    missing=prior(a.allow_missing_local);env=metadata(a.build_dir);require(a.mode!='formal' or env['cmake']['USE_CUDA']=='ON' and not missing,'formal CUDA');cases=plan(a.mode,a.cpu_torch);r=dict(task='F10-T02',schema_version=1,mode=a.mode,cpu_torch=a.cpu_torch,timing=TIMING,missing=missing,environment=env,source_sha256_lf=source_pins(),executable_sha256=file_sha(exe(a.build_dir)),cases=[]);blob=bytearray()
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp);w=temp/'weights.bin';current=None
        for c in cases:
            if current!=c['model']:
                w.unlink(missing_ok=True);pin=weights(c['config'],w,fast=a.mode=='formal');current=c['model'];print('MODEL:',current,pin,flush=True)
            inp=temp/'ids.txt';out=temp/'trace.fp32';ctl=temp/'control.json';t=tokens(c);inp.write_text('\n'.join(' '.join(map(str,x)) for x in t),encoding='ascii');ctl.write_text(json.dumps(dict(control=c,tokens=t)),encoding='utf-8');ac=dict(control=c,token_sha256=sha(json.dumps(t,separators=(',',':')).encode()),weights=pin,backends=[]);ref=None
            for label in c['labels']:
                out.unlink(missing_ok=True);print('RUN:',c['id'],label,flush=True)
                if label.startswith('Torch'):
                    result=temp/'torch.json';result.unlink(missing_ok=True);cmd=[sys.executable,'-u',str(ROOT/'scripts/torch_scaling_worker.py'),'--control',str(ctl),'--weights',str(w),'--backend',label,'--capture',str(out),'--out',str(result)];subprocess.run(cmd,check=True);a0=read(result)
                else:
                    cmd=[str(exe(a.build_dir)),str(w),label,c['phase'],str(c['batch']),str(c['prompt']),str(c['warmup']),str(c['runs']),str(inp),str(out)];p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);print(p.stderr,flush=True);require(p.returncode==0,f"{label} failed ({p.returncode})");a0=dict(rows=parse_rows(p.stdout),log=p.stderr)
                raw=out.read_bytes();ref=raw if ref is None else ref;e,_=compare_capture(raw,ref,c['config']['vocab_size']);ac['backends'].append(dict(a0,label=label,capture_sha256=sha(raw)));blob.extend(raw);print('PASS:',c['id'],label,'max abs',e,flush=True)
            r['cases'].append(ac)
    r['capture_sha256']=sha(blob);r['summary']=audit(r,blob,a.build_dir);return r,blob

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=('smoke','formal'),default='smoke');p.add_argument('--cpu-torch',action='store_true');p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args();a.build_dir=a.build_dir.resolve()
    if a.verify_report:r=read(a.verify_report);s=audit(r,a.capture.read_bytes(),a.build_dir)
    else:
        require(a.out and not a.out.exists() and not a.capture.exists() and (not a.allow_missing_local or a.mode=='smoke'),'new outputs');r,blob=run(a);s=r['summary'];a.out.parent.mkdir(parents=True,exist_ok=True);a.capture.parent.mkdir(parents=True,exist_ok=True);a.capture.write_bytes(blob);a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
    for g in s['groups']:print(f"PASS: {g['case']} {g['backend']} {g['latency_ms']['median']:.4f} ms; {g['tokens_s']['median']:.2f} tokens/s")
    print(f"PASS: {s['measured']} measured + {s['warmup']} warmup, {s['captured_logits']} captured/comparison logits; max abs={s['max_abs']:.9g}")
if __name__=='__main__':main()
