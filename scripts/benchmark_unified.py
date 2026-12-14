"""F10-T01 matched FP32 cached prefill/decode (forced IDs), C++ and Torch SDPA."""
import argparse,base64,json,math,platform,random,struct,subprocess,sys,tempfile
from pathlib import Path
from benchmark_cpu_inference import metadata,stats
from benchmark_cuda_opt_inference import parse_csv,digest,compare_capture
from verify_generation import ROOT,ARTIFACTS,inputs,require,file_sha,sha
from package_continuous_colab import diagnostic_config_pins

PIN='docs/evidence/F09_T04_validation.json'
MARKER=b'\n# F10-T01:'
SOURCES=('CMakeLists.txt','src/inference/unified_benchmark.cpp','scripts/benchmark_unified.py','scripts/torch_fp32_reference.py','scripts/torch_unified_worker.py','tests/unit/test_unified_benchmark.py')
CPP=('CPU-seq','CPU-MT2','CUDA-naive','CUDA-opt')
TORCH=('Torch-CPU','Torch-GPU','Torch-compiled')
TIMING='batch1 FP32 cached; host-ready prefill and forced decode; D2H and completion included; cache, weights, prompt tensors and opt workspace prepared outside timed region; no sampling/tokenization; C++ and Torch measured in separate sequential passes on same host'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def prior(allow_missing=False):
    pins=read(ROOT/PIN)['bundle_members_sha256'];require(len(pins)==281,'prior count');missing=[]
    for n,h in pins.items():
        p=ROOT/n;require(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
        if not p.is_file():
            require(allow_missing and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
        raw=p.read_bytes()
        if n=='CMakeLists.txt':
            raw=raw.replace(b'\r\n',b'\n');require(raw.count(MARKER)==1,'CMake marker');raw=raw.split(MARKER,1)[0]
        if sha(raw)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in raw,'binary drift '+n)
        lf=raw.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior drift '+n)
    print(f'PASS: {len(pins)-len(missing)}/281 prior members, CMake prefix preserved; {len(missing)} missing');return missing

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}
def controls(mode):
    require(mode in ('smoke','formal'),'mode');model,lens,warm,runs,steps=('tiny_random',[1,8],1,2,4) if mode=='smoke' else ('trained',[1,8,32,128,241],2,10,15)
    pins=inputs(ARTIFACTS);pins.update({str(Path(n).relative_to(ARTIFACTS.relative_to(ROOT))).replace('\\','/'):h for n,h in diagnostic_config_pins().items()});cfg=read(ARTIFACTS/model/'config.json');rng=random.Random(1337);ids=[rng.randrange(cfg['vocab_size']) for _ in range(lens[-1]+steps)];require(lens[-1]+steps<=cfg['context'],'context')
    return dict(mode=mode,model=model,lengths=lens,warmup=warm,runs=runs,steps=steps,config=cfg,token_ids=ids,seed=1337,artifact_sha256=pins,timing=TIMING)

def frozen_audit(vectors,c):
    ref=[]
    for case in read(ARTIFACTS/c['model']/'incremental_reference.json')['cases']:
        ref.append(case['prefill_logits']);ref.extend(x['logits'] for x in case['decode'])
    require(len(vectors)==len(ref),'frozen vector count');v=c['config']['vocab_size'];maxerr=0
    for a,b in zip(vectors,ref):
        require(len(a)==len(b)==v,'frozen shape');e,_=compare_capture(struct.pack(f'<{v}f',*a),struct.pack(f'<{v}f',*b),v);maxerr=max(maxerr,e)
    return dict(vectors=len(ref),logits=len(ref)*v,max_abs=maxerr)

def summarize(rows,c,labels):
    result=[]
    for n in c['lengths']:
        groups=[]
        for label in labels:
            rr=[x for x in rows if x['prompt']==n and x['label']==label and not x['warmup']];require(len(rr)==c['runs'],'measured count');p=[r['prefill_ns']/1e6 for r in rr];d=[r['decode_ns']/1e6/c['steps'] for r in rr];tot=[a+b*c['steps'] for a,b in zip(p,d)]
            groups.append(dict(prompt=n,backend=label,runs=len(rr),prefill_ms=stats(p),decode_ms_per_token=stats(d),total_ms=stats(tot),prefill_tokens_s=stats([1000*n/a for a in p]),decode_tokens_s=stats([1000/a for a in d])))
        for g in groups:
            g['speedup_vs_seq']={phase:groups[0][phase]['median']/g[phase]['median'] for phase in ('prefill_ms','decode_ms_per_token','total_ms')}
        result.extend(groups)
    return result

def audit(r,cap,build=None):
    require(r['task']=='F10-T01' and r['schema_version']==1,'report identity');c=controls(r['mode']);require(all(r[k]==v for k,v in c.items()),'controls');require(r['source_sha256_lf']==source_pins() and sha(cap)==r['capture_sha256'],'source/capture hash')
    cpp=CPP if r['environment']['cmake']['USE_CUDA']=='ON' else CPP[:2];require(r['environment']['cmake']['CMAKE_BUILD_TYPE']=='Release','Release');require(r['cpp_labels']==list(cpp),'C++ labels');require(c['mode']!='formal' or cpp==CPP,'formal CUDA required');require(c['mode']!='formal' or not r.get('missing'),'formal source closure')
    if build:require(file_sha(exe(build))==r['executable_sha256'],'binary hash')
    labels=list(cpp);allrows=[];v=c['config']['vocab_size'];count=(c['steps']+1)*v;size=4*count;nl=len(c['lengths']);cache=4*c['config']['n_layers']*c['config']['d_model']*(2*c['config']['context']+c['config']['conv_width']-1);nc=len(cpp);sig={};errors={};offset=nl*nc*size;require(len(cap)>=offset,'capture C++ length')
    for i,n in enumerate(c['lengths']):
        ref=cap[i*nc*size:(i*nc+1)*size]
        for k,label in enumerate(cpp):
            data=cap[(i*nc+k)*size:(i*nc+k+1)*size];e,f=compare_capture(data,ref,v);sig[n,k]=(digest(data),e,f);errors.setdefault(label,[]).append(e)
    expected=[(n,(i+j)%nc,j,int(j<c['warmup'])) for n in c['lengths'] for j in range(c['runs']+c['warmup']) for i in range(nc)];require(len(r['cpp_rows'])==len(expected),'C++ rows')
    for row,(n,k,j,w) in zip(r['cpp_rows'],expected):
        require((row['prompt'],row['backend'],row['round'],row['warmup'])==(n,k,j,w),'C++ schedule');h,e,f=sig[n,k];require(row['output_fnv64']==h and math.isclose(row['max_abs'],e,rel_tol=1e-13) and math.isclose(row['max_tolerance_fraction'],f,rel_tol=1e-13),'C++ capture');require(row['position']==n+c['steps'] and row['cache_bytes']==cache and row['logits_verified']==count and row['prefill_ns']>0 and row['decode_ns']>0,'C++ metrics');allrows.append(dict(row,label=cpp[k]))
    wanted=list(TORCH) if c['mode']=='formal' else ['Torch-CPU'] if r['torch_requested'] else []
    require(list(r['torch'])==wanted and r['torch_requested']==bool(wanted),'Torch schedule');frozen={}
    for label in wanted:
        t=r['torch'][label]
        if t['status']=='unavailable':require(label=='Torch-compiled' and isinstance(t['reason'],str) and t['reason'] and t['log'],'unavailable backend');continue
        require(t['status']=='pass' and t['backend']==label,'Torch status');env=t['environment'];require(env['threads']==2 and env['interop_threads']==1 and env['matmul_precision']=='highest' and not env['matmul_tf32'] and not env['cudnn_tf32'] and env['cudnn_deterministic'] and not env['flash_sdp'] and not env['mem_efficient_sdp'] and env['math_sdp'],'Torch precision');require(env['device']==('cpu' if label=='Torch-CPU' else 'cuda'),'Torch device')
        if label=='Torch-compiled':
            require(env['compile_mode']=='reduce-overhead' and len(env['compile_counts'])==nl and all(x['prompt']==n and x['graphs_after_warmup']==x['graphs_after_measurement']>0 for n,x in zip(c['lengths'],env['compile_counts'])),'compile warmup');require(not t['frozen'],'compiled frozen unexpected')
        else:frozen[label]=frozen_audit(t['frozen'],c)
        labels.append(label);rr=t['rows'];require(len(rr)==nl*(c['warmup']+c['runs']),'Torch row count')
        for i,n in enumerate(c['lengths']):
            data=cap[offset+i*size:offset+(i+1)*size];ref=cap[i*nc*size:(i*nc+1)*size];e,_=compare_capture(data,ref,v);errors.setdefault(label,[]).append(e);h=sha(data)
            for j in range(c['warmup']+c['runs']):
                x=rr[i*(c['warmup']+c['runs'])+j];require((x['prompt'],x['round'],x['warmup'])==(n,j,int(j<c['warmup'])) and x['capture_sha256']==h,'Torch schedule/capture');require(x['position']==n+c['steps'] and x['cache_bytes']==cache and x['logits_verified']==count and type(x['prefill_ns']) is int and type(x['decode_ns']) is int and min(x['prefill_ns'],x['decode_ns'])>0,'Torch metrics');allrows.append(dict(x,label=label))
        offset+=nl*size
    require(len(cap)==offset,'capture length');summary=dict(groups=summarize(allrows,c,labels),labels=labels,measured_runs=len(labels)*nl*c['runs'],warmup_runs=len(labels)*nl*c['warmup'],captured_logits=len(cap)//4,runner_checked_logits=len(allrows)*count,max_abs={k:max(x) for k,x in errors.items()},frozen=frozen)
    if 'summary' in r:require(r['summary']==summary,'summary mismatch')
    return summary

def exe(build):return build/('data_unified_benchmark.exe' if platform.system()=='Windows' else 'data_unified_benchmark')
def run(a):
    missing=prior(a.allow_missing_local);c=controls(a.mode);env=metadata(a.build_dir);cuda=env['cmake']['USE_CUDA']=='ON';require(a.mode!='formal' or cuda,'formal CUDA required');cpp=CPP if cuda else CPP[:2];wanted=list(TORCH) if a.mode=='formal' else ['Torch-CPU'] if a.cpu_torch else []
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);capture=d/'cpp.bin';ctl=d/'controls.json';ctl.write_text(json.dumps(c),encoding='utf-8');cmd=[str(exe(a.build_dir)),str(ARTIFACTS/c['model']/'weights.bin'),str(c['runs']),str(c['warmup']),str(c['steps']),','.join(map(str,c['lengths'])),str(capture),*map(str,c['token_ids'])];rows=parse_csv(subprocess.check_output(cmd,text=True));cap=capture.read_bytes();torch={}
        for label in wanted:
            out=d/f'{label}.json';log=''
            try:
                cp=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/torch_unified_worker.py'),'--controls',str(ctl),'--backend',label,'--out',str(out)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=900 if label=='Torch-compiled' else 600);log=cp.stdout;print(log,flush=True);require(cp.returncode==0,'worker exit '+str(cp.returncode));t=read(out);raw=base64.b64decode(t.pop('capture'),validate=True);require(len(raw)==len(c['lengths'])*(c['steps']+1)*c['config']['vocab_size']*4,'Torch capture size')
                # Check optional compiled output before accepting it; never publish failed timings.
                if label=='Torch-compiled':
                    size=(c['steps']+1)*c['config']['vocab_size']*4
                    for i in range(len(c['lengths'])):compare_capture(raw[i*size:(i+1)*size],cap[i*len(cpp)*size:(i*len(cpp)+1)*size],c['config']['vocab_size'])
                torch[label]=dict(t,status='pass',log=log);cap+=raw
            except Exception as e:
                if label!='Torch-compiled':raise
                if isinstance(e,subprocess.TimeoutExpired):log=(e.stdout or b'').decode(errors='replace') if isinstance(e.stdout,bytes) else (e.stdout or '')
                torch[label]=dict(status='unavailable',reason=f'{type(e).__name__}: {e}',log=log or repr(e));print('UNAVAILABLE:',label,torch[label]['reason'],flush=True)
        r=dict(task='F10-T01',schema_version=1,**c,missing=missing,environment=env,source_sha256_lf=source_pins(),executable_sha256=file_sha(exe(a.build_dir)),cpp_labels=list(cpp),cpp_rows=rows,torch_requested=bool(wanted),torch=torch,capture_sha256=sha(cap));r['summary']=audit(r,cap,a.build_dir)
    return r,cap

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=('smoke','formal'),default='smoke');p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--cpu-torch',action='store_true');p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--capture',type=Path,required=True);p.add_argument('--verify-report',type=Path);a=p.parse_args();a.build_dir=a.build_dir.resolve()
    if a.verify_report:r=read(a.verify_report);s=audit(r,a.capture.read_bytes(),a.build_dir)
    else:
        require(a.out and not a.out.exists() and not a.capture.exists(),'new output required');require(not a.allow_missing_local or a.mode=='smoke','no formal partial pins');r,cap=run(a);s=r['summary'];a.out.parent.mkdir(parents=True,exist_ok=True);a.capture.parent.mkdir(parents=True,exist_ok=True);a.capture.write_bytes(cap);a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
    for g in s['groups']:print(f"PASS: N={g['prompt']} {g['backend']}: prefill {g['prefill_ms']['median']:.4f} ms, decode {g['decode_ms_per_token']['median']:.4f} ms/token")
    print(f"PASS: {s['measured_runs']} measured + {s['warmup_runs']} warmup, {s['captured_logits']} captured logits, {s['runner_checked_logits']} runner-checked logits; {len(s['labels'])} backends")
if __name__=='__main__':main()
