"""S4/S6/S7 complement. Each raw report is preserved before independent auditing."""
import argparse, base64, json, math, os, platform, random, statistics, subprocess, sys, time, zipfile
from pathlib import Path
from benchmark_sampled import ROOT, read, require, file_sha, sha
from benchmark_unified import ARTIFACTS, controls, compare_capture
from verify_generation import MERGES, MERGES_SHA, read_merges, expansions, args, invoke
from verify_inference_server import audit_baseline, FIELDS
from benchmark_concurrent import CASES, REQUESTS, audit_server, dist
from train_bpe_cpu import DATA, PIN as CORPUS_PIN, verify_train
from import_references import run as verify_refs
PIN='docs/evidence/F10_T03A_validation.json'; MARKER=b'\n# F10-T03B:'
SOURCES=('CMakeLists.txt','src/inference/scoreboard_attention.cpp','scripts/benchmark_complementary.py','scripts/scoreboard_torch.py','scripts/scoreboard_hf_bpe.py','tests/unit/test_complementary_benchmark.py')
BPE_REFERENCE='docs/evidence/F02_T01_cpu_seq_reported.json'; UNIFIED='docs/evidence/F10_T01_ColabEvidence.zip'
BRANCH='feature/complementary-scoreboard'; HEAD='bb3c658'
NEW=set(SOURCES)|{PIN,BPE_REFERENCE,UNIFIED,CORPUS_PIN.relative_to(ROOT).as_posix(),'scripts/package_complementary_colab.py','scripts/run_complementary_colab.py','notebooks/22_complementary_scoreboard.ipynb'}|{(DATA/n).relative_to(ROOT).as_posix() for n in ('manifest.json','train.txt','train.offsets.tsv')}

def matches(raw,h,text=True):
    if sha(raw)==h:return True
    if not text or b'\0' in raw:return False
    lf=raw.replace(b'\r\n',b'\n');return h in (sha(lf),sha(lf.replace(b'\n',b'\r\n')))

def prior(allow=False):
    pins=read(ROOT/PIN)['bundle_members_sha256'];require(len(pins)==306,'prior count');missing=[]
    for n,h in pins.items():
        p=ROOT/n;require(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
        if not p.is_file():require(allow and (n.startswith('reference/upstream/') or n==MERGES.relative_to(ROOT).as_posix()),'missing '+n);missing.append(n);continue
        raw=p.read_bytes()
        if n=='CMakeLists.txt':
            raw=raw.replace(b'\r\n',b'\n');require(raw.count(MARKER)==1,'CMake marker');raw=raw.split(MARKER,1)[0]
        require(matches(raw,h,not n.startswith(('artifacts/','reference/upstream/','models/'))),'prior drift '+n)
    print(f'PASS: {306-len(missing)}/306 prior members, CMake prefix preserved; {len(missing)} missing',flush=True);return missing

def member_names():return set(read(ROOT/PIN)['bundle_members_sha256'])|NEW

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}

def exe(build,name):return build/(name+('.exe' if platform.system()=='Windows' else ''))

def save(path,data):path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def exec_json(cmd,env=None,timeout=600):
    p=subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,capture_output=True,text=True,errors='replace',timeout=timeout)
    require(p.returncode==0,f'command failed {cmd}: {p.stderr[-4000:]} {p.stdout[-1000:]}');return json.loads(p.stdout)

def spec(mode,torch_cpu=False):
    if mode=='smoke':return (8,16),32,4,(0,4),('CPU-seq','CPU-MT2')+(('Torch-CPU',) if torch_cpu else ()),1,2
    require(mode=='formal','mode');return (512,1024,2048),256,4,(0,128),('CPU-seq','CPU-MT2','CUDA-naive','CUDA-opt','Torch-CPU','Torch-GPU'),2,10

def attention_plan(mode,torch_cpu=False):
    ns,d,h,ws,labels,warm,runs=spec(mode,torch_cpu);return [(n,d,h,w,label,warm,runs) for n in ns for w in ws for label in labels]

def capture_error(raw,ref):
    import numpy as np
    require(len(raw)==len(ref) and len(raw)>0 and len(raw)%4==0,'capture shape');a=np.frombuffer(raw,dtype='<f4').astype(np.float64);b=np.frombuffer(ref,dtype='<f4').astype(np.float64);require(np.isfinite(a).all() and np.isfinite(b).all(),'finite');e=np.abs(a-b);fraction=e/(.001+.0001*np.abs(b));require(float(fraction.max())<=1,'attention tolerance');return float(e.max()),float(fraction.max())

def audit_attention(report,folder,build=None):
    require(report['task']=='S4' and report['source_sha256_lf']==source_pins(),'attention source');plan=attention_plan(report['mode'],report['torch_cpu']);require(len(report['groups'])==len(plan),'attention groups');summ=[];refs={};values=0
    if build:require(report['executable_sha256']==file_sha(exe(build,'data_scoreboard_attention')),'attention exe')
    for i,(g,expected) in enumerate(zip(report['groups'],plan)):
        n,d,h,w,b,warm,runs=expected;require(tuple(g[k] for k in ('n','d','heads','window','backend','warmup','runs'))==expected,'attention schedule');require(g['capture']==f'attention_{i:02d}.fp32','capture name');raw=(folder/g['capture']).read_bytes();require(sha(raw)==g['sha256'] and len(raw)==n*d*4,'attention capture');key=(n,w)
        if b=='CPU-seq':refs[key]=raw
        e,f=capture_error(raw,refs[key]);t=g['times_ns'];require(len(t)==warm+runs and all(type(x) is int and x>0 for x in t),'attention times');values+=n*d
        summ.append(dict(n=n,d=d,heads=h,window=w,backend=b,median_ms=statistics.median(t[warm:])/1e6,max_abs=e,max_fraction=f))
    summary=dict(groups=summ,measured=sum(x[-1] for x in plan),warmup=sum(x[-2] for x in plan),captured_values=values,repeat_checked_values=sum(x[0]*x[1]*(x[-1]+x[-2]) for x in plan),max_abs=max(x['max_abs'] for x in summ));require('summary' not in report or report['summary']==summary,'attention summary');return summary

def attention(build,out,mode,torch_cpu):
    r=dict(task='S4',mode=mode,torch_cpu=torch_cpu,source_sha256_lf=source_pins(),executable_sha256=file_sha(exe(build,'data_scoreboard_attention')),groups=[])
    for i,(n,d,h,w,b,warm,runs) in enumerate(attention_plan(mode,torch_cpu)):
        print('RUN S4:',n,w,b,flush=True);cap=out/f'attention_{i:02d}.fp32'
        if b.startswith('Torch'):
            result=out/f'attention_{i:02d}_torch.json';subprocess.run([sys.executable,str(ROOT/'scripts/scoreboard_torch.py'),'attention','--device','cuda' if b=='Torch-GPU' else 'cpu','--out',str(result),'--capture',str(cap),'--n',str(n),'--d',str(d),'--heads',str(h),'--window',str(w),'--rounds',str(warm+runs)],check=True,timeout=600);times=read(result)['times']
        else:times=exec_json([exe(build,'data_scoreboard_attention'),n,d,h,w,b,warm+runs,cap])
        r['groups'].append(dict(n=n,d=d,heads=h,window=w,backend=b,warmup=warm,runs=runs,capture=cap.name,sha256=file_sha(cap),times_ns=times));save(out/'attention.json',r)
    r['summary']=audit_attention(r,out,build);save(out/'attention.json',r);print('PASS S4:',{k:v for k,v in r['summary'].items() if k!='groups'},flush=True);return r

BPE_LABELS=('cpu_seq','cpu_mt','cuda_naive','cuda_opt','hf-bytelevel')
def bpe_order():
    rng=random.Random(1337);order=[]
    for _ in range(12):
        row=list(BPE_LABELS);rng.shuffle(row);order.append(row)
    return order

def audit_bpe(r,folder):
    manifest=verify_train(DATA,CORPUS_PIN);ref=read(ROOT/BPE_REFERENCE);require(r['task']=='S6' and r['corpus_sha256']==manifest['files']['train.txt'] and r['offsets_sha256']==manifest['files']['train.offsets.tsv'],'BPE identity');require(r['order']==bpe_order(),'BPE schedule');rows=r['rows'];require(len(rows)==60,'BPE rounds');summary=[];hf_hashes=set()
    for i,(row,(round_,label)) in enumerate(zip(rows,[(j,b) for j,bs in enumerate(bpe_order()) for b in bs])):
        require((row['round'],row['warmup'],row['backend'])==(round_,round_<2,label),'BPE row');require(row['documents']==64 and row['input_tokens']==2575039 and row['vocab_size']==1024 and row['merges']==768,'BPE counts');require(all(isinstance(row[k],(int,float)) and math.isfinite(row[k]) and row[k]>0 for k in ('training_seconds','subprocess_wall_seconds')),'BPE timing');require(row['model_file']==f'bpe_{i:02d}.'+('json' if label=='hf-bytelevel' else 'tsv'),'BPE artifact name');raw=(folder/row['model_file']).read_bytes();require(sha(raw)==row['model_sha256'],'BPE artifact hash')
        if label=='hf-bytelevel':
            model=json.loads(raw);require(len(model['model']['vocab'])==1024 and len(model['model']['merges'])==768 and row['roundtrip_documents']==64 and row['rayon_threads']=='2' and row['version'],'HF controls');hf_hashes.add(row['model_sha256'])
        else:require(row['model_sha256']==MERGES_SHA and row['output_tokens']==ref['output_tokens'] and (label!='cpu_mt' or row['workers']==2),'DATA exact merges')
        require(0<row['output_tokens']<=row['input_tokens'],'BPE output count')
    for label in BPE_LABELS:
        rr=[x for x in rows if x['backend']==label and not x['warmup']];summary.append(dict(backend=label,median_train_s=statistics.median(x['training_seconds'] for x in rr),median_wall_s=statistics.median(x['subprocess_wall_seconds'] for x in rr),output_tokens_min=min(x['output_tokens'] for x in rr),output_tokens_max=max(x['output_tokens'] for x in rr)))
    s=dict(groups=summary,measured=50,warmup=10,hf_distinct_model_hashes=len(hf_hashes));require('summary' not in r or r['summary']==s,'BPE summary');return s

def bpe(build,out):
    m=verify_train(DATA,CORPUS_PIN);require(file_sha(MERGES)==MERGES_SHA,'real BPE');r=dict(task='S6',corpus_sha256=m['files']['train.txt'],offsets_sha256=m['files']['train.offsets.tsv'],order=bpe_order(),rows=[]);env=dict(os.environ,RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='true')
    names=dict(cpu_seq='data_bpe_cli',cpu_mt='data_bpe_mt_cli',cuda_naive='data_bpe_cuda_cli',cuda_opt='data_bpe_cuda_opt_cli')
    for j,labels in enumerate(r['order']):
        for label in labels:
            print('RUN S6:',j,label,flush=True);f=out/('bpe_%02d'%len(r['rows'])+('.json' if label=='hf-bytelevel' else '.tsv'));cmd=[sys.executable,ROOT/'scripts/scoreboard_hf_bpe.py',DATA/'train.txt',DATA/'train.offsets.tsv',f] if label=='hf-bytelevel' else [exe(build,names[label]),'train',DATA/'train.txt',DATA/'train.offsets.tsv','1024',f]+(['2'] if label=='cpu_mt' else []);start=time.perf_counter_ns();row=exec_json(cmd,env=env);row.update(round=j,warmup=j<2,model_file=f.name,model_sha256=file_sha(f),subprocess_wall_seconds=(time.perf_counter_ns()-start)/1e9);require(row['backend']==label,'BPE backend');r['rows'].append(row);save(out/'bpe.json',r)
    r['summary']=audit_bpe(r,out);save(out/'bpe.json',r);print('PASS S6: 60 rounds',flush=True);return r

def audit_torch_server(x,merges,exp,clients,warm,runs):
    require(x['backend'] in ('torch-cpu','torch-cuda') and (x['clients'],x['warmup'],x['runs'])==(clients,warm,runs),'Torch serving identity');base=x['baseline'];require(len(base)==3,'baseline count');sampled=sum(audit_baseline(b,c,x['backend'],merges,exp) for b,c in zip(base,CASES));require(len(x['rounds'])==warm+runs,'waves');lat=[];ttft=[];itl=[];queue=[];through=[];req=[];n=clients*REQUESTS;tokens=clients*44
    for j,r in enumerate(x['rounds']):
        elapsed=r['elapsed_ns'];require(r['round']==j and r['warmup']==(j<warm) and type(elapsed) is int and elapsed>0 and len(r['rows'])==n,'wave');seen=set();per=[0]*clients
        for row in r['rows']:
            i,k=row['client'],row['request'];c=(i+k)%3;require(type(i) is int and type(k) is int and 0<=i<clients and 0<=k<REQUESTS and (i,k) not in seen and row['case']==c,'request');seen.add((i,k));require(all(row[f]==base[c][f] for f in FIELDS),'Torch response')
            a,b,d,t=(row[f] for f in ('client_ns','queue_ns','service_ns','ttft_ns'));gaps=row['itl_ns'];require(all(type(v) is int and v>=0 for v in (a,b,d,t,*gaps)) and 0<a<=elapsed and b+d<=a and b<=t and t+sum(gaps)<=b+d and len(gaps)==len(row['generated_ids'])-1,'Torch timing conservation');per[i]+=a
            if j>=warm:lat.append(a);queue.append(b);ttft.append(t);itl.extend(gaps)
        require(all(a<=elapsed for a in per),'closed loop');
        if j>=warm:through.append(tokens*1e9/elapsed);req.append(n*1e9/elapsed)
    return dict(backend=x['backend'],policy='fifo',clients=clients,slots=1,median_tokens_s=statistics.median(through),median_requests_s=statistics.median(req),measured_requests=n*runs,measured_tokens=tokens*runs,latency=dist(lat),ttft=dist(ttft),itl=dist(itl),queue=dist(queue),baseline_decisions=sampled)

def audit_serving(r,merges_path=MERGES):
    require(r['task']=='S7' and r['merges_sha256']==file_sha(merges_path),'S7 identity');merges=read_merges(merges_path);exp=expansions(merges);b=r['data_baseline'];require(len(b)==3,'DATA baseline');n=sum(audit_baseline(x,c,'cuda-opt',merges,exp) for x,c in zip(b,CASES));require(n==22,'DATA decisions');require([x['policy'] for x in r['data']]==['fifo','static','continuous'],'S7 DATA policies');groups=[audit_server(x,b,'cuda-batch',16,x['policy'],2,10) for x in r['data']];groups.append(audit_torch_server(r['torch'],merges,exp,16,2,10));require(r['torch']['backend']=='torch-cuda','S7 GPU');same=[];maxerr=0;compared=0
    for a,t in zip(b,r['torch']['baseline']):
        equal=True
        for i,(x,y) in enumerate(zip(a['logits'],t['logits'])):
            if equal:
                require(len(x)==len(y)==1024,'baseline shape');maxerr=max(maxerr,max(abs(v-w) for v,w in zip(x,y)));require(all(abs(v-w)<=.001+.0001*abs(v) for v,w in zip(x,y)),'same-prefix S7 tolerance');compared+=1024
            equal=equal and a['generated_ids'][i]==t['generated_ids'][i]
        same.append(equal)
    s=dict(groups=groups,all_requests=4*16*6*12,all_tokens=4*16*44*12,measured_requests=4*16*6*10,measured_tokens=4*16*44*10,baseline_decisions=44,identical_natural_cases=same,equal_prefix_logits=compared,max_abs=maxerr);require('summary' not in r or r['summary']==s,'S7 summary');return s

def serving(build,out):
    weights=ARTIFACTS/'trained/weights.bin';r=dict(task='S7',merges_sha256=file_sha(MERGES),data_baseline=[],data=[]);require(r['merges_sha256']==MERGES_SHA,'real BPE')
    for prompt,count,mode,seed in CASES:
        cmd=args(exe(build,'data_generate'),weights,MERGES,'cuda-opt',prompt.encode(),count,mode);cmd[cmd.index('--seed')+1]=str(seed);r['data_baseline'].append(invoke(cmd))
    for policy in ('fifo','static','continuous'):
        print('RUN S7: DATA',policy,flush=True);r['data'].append(exec_json([exe(build,'data_concurrent_benchmark'),'server',weights,MERGES,'cuda-batch',16,policy,2,10]));save(out/'serving.json',r)
    print('RUN S7: Torch FIFO',flush=True);p=out/'serving_torch.json';subprocess.run([sys.executable,str(ROOT/'scripts/scoreboard_torch.py'),'serving','--device','cuda','--out',str(p),'--merges',str(MERGES)],check=True,timeout=600);r['torch']=read(p);save(out/'serving.json',r);r['summary']=audit_serving(r);save(out/'serving.json',r);print('PASS S7:',{k:v for k,v in r['summary'].items() if k!='groups'},flush=True);return r


def compiled_retry(out):
    ctl=out/'compiled_controls.json';c=controls('formal');save(ctl,c);result=out/'compiled_worker.json';log=out/'compiled_retry.txt';env=dict(os.environ,TORCHINDUCTOR_COMPILE_THREADS='1');status=dict(status='unavailable',compile_threads=1)
    try:
        p=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/torch_unified_worker.py'),'--controls',str(ctl),'--backend','Torch-compiled','--out',str(result)],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=900);log.write_text(p.stdout,encoding='utf-8');require(p.returncode==0,'worker exit '+str(p.returncode));t=read(result);s=audit_compiled(t,c);status=dict(status='pass',compile_threads=1,summary=s)
    except Exception as e:
        if isinstance(e,subprocess.TimeoutExpired):log.write_text((e.stdout or b'').decode(errors='replace') if isinstance(e.stdout,bytes) else (e.stdout or ''),encoding='utf-8')
        status['reason']=f'{type(e).__name__}: {e}';print('UNAVAILABLE compiled:',status['reason'],flush=True)
    save(out/'compiled_status.json',status);return status

def audit_compiled(t,c):
    env=t['environment'];require(t['backend']=='Torch-compiled' and env['device']=='cuda' and env['matmul_precision']=='highest' and not env['matmul_tf32'] and not env['cudnn_tf32'] and env['math_sdp'] and not env['flash_sdp'] and not env['mem_efficient_sdp'],'compiled environment');require(env['compile_mode']=='reduce-overhead' and len(env['compile_counts'])==len(c['lengths']) and all(x['prompt']==n and x['graphs_after_warmup']==x['graphs_after_measurement']>0 for n,x in zip(c['lengths'],env['compile_counts'])),'compile stability')
    with zipfile.ZipFile(ROOT/UNIFIED) as z:
        old=json.loads(z.read('F10_T01_unified_colab.json'));ref=z.read('F10_T01_unified_colab.fp32');require(old['mode']=='formal' and old['capture_sha256']==sha(ref) and old['cpp_labels']==['CPU-seq','CPU-MT2','CUDA-naive','CUDA-opt'],'prior reference')
    raw=base64.b64decode(t['capture'],validate=True);size=(c['steps']+1)*c['config']['vocab_size']*4;require(len(raw)==size*len(c['lengths']) and len(t['rows'])==len(c['lengths'])*(c['runs']+c['warmup']),'compiled capture');groups=[]
    for i,n in enumerate(c['lengths']):
        data=raw[i*size:(i+1)*size];e,_=compare_capture(data,ref[i*4*size:(i*4+1)*size],1024);rr=t['rows'][i*12:(i+1)*12];require(all((x['prompt'],x['round'],x['warmup'],x['capture_sha256'],x['position'])==(n,j,int(j<2),sha(data),n+c['steps']) and type(x['prefill_ns']) is int and type(x['decode_ns']) is int and min(x['prefill_ns'],x['decode_ns'])>0 for j,x in enumerate(rr)),'compiled rows');groups.append(dict(prompt=n,prefill_ms=statistics.median(x['prefill_ns']/1e6 for x in rr[2:]),decode_ms_per_token=statistics.median(x['decode_ns']/1e6/c['steps'] for x in rr[2:]),max_abs=e))
    return dict(groups=groups,captured_logits=len(raw)//4,measured=50,warmup=10)

def main():
    p=argparse.ArgumentParser();p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('smoke','formal'),default='smoke');p.add_argument('--cpu-torch',action='store_true');p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args();out=a.out.resolve();build=a.build_dir.resolve();require(not a.allow_missing_local or a.mode=='smoke','formal closure');prior(a.allow_missing_local)
    if a.verify:
        r=read(out/'attention.json');require(r['mode']==a.mode,'mode');print('PASS S4:',{k:v for k,v in audit_attention(r,out,build).items() if k!='groups'})
        if a.mode=='formal':
            audit_bpe(read(out/'bpe.json'),out);audit_serving(read(out/'serving.json'));s=read(out/'compiled_status.json');require(s['compile_threads']==1 and s['status'] in ('pass','unavailable'),'compiled status')
            if s['status']=='pass':require(audit_compiled(read(out/'compiled_worker.json'),controls('formal'))==s['summary'],'compiled summary')
            else:require(s['reason'] and (out/'compiled_retry.txt').is_file(),'compiled failure evidence')
            print('PASS: S4/S6/S7 and compiled status audited')
    else:
        out.mkdir(parents=True,exist_ok=False);attention(build,out,a.mode,a.cpu_torch)
        if a.mode=='formal':bpe(build,out);serving(build,out);compiled_retry(out)
if __name__=='__main__':main()
