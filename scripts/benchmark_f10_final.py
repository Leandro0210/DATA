"""Final complementary measurements. Frozen training/model inputs; no new learned DATA model."""
import csv,hashlib,json,math,os,random,statistics,subprocess,sys,time
from pathlib import Path
from array import array
from verify_generation import ROOT,ARTIFACTS,MERGES,MERGES_SHA,read_merges,expansions,decode,args,invoke,file_sha
from train_bpe_cpu import DATA,PIN,verify_train
from benchmark_concurrent import CASES,dist
from verify_inference_server import audit_baseline,FIELDS
from package_f10_profile_colab import require,sha
WARM,RUNS=2,10
LABELS=('cpu_seq','cpu_mt','cuda_naive','cuda_opt','hf-bytelevel')
EXE=dict(zip(LABELS[:4],('data_bpe_cli','data_bpe_mt_cli','data_bpe_cuda_cli','data_bpe_cuda_opt_cli')))
SPLITS=('train','val','test')

def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def distribution(xs):
    require(len(xs)==RUNS and all(math.isfinite(x) and x>0 for x in xs),'formal positive samples');return dict(median=statistics.median(xs),min=min(xs),max=max(xs),p05=statistics.quantiles(xs,n=20,method='inclusive')[0],p95=statistics.quantiles(xs,n=20,method='inclusive')[-1])
def documents(split):
    p=DATA/(split+'.txt');o=DATA/(split+'.offsets.tsv');pin=json.loads(PIN.read_text());raw=p.read_bytes();require(file_sha(p)==pin['files'][p.name] and file_sha(o)==pin['files'][o.name],'split hash '+split)
    docs=[]
    with o.open(encoding='utf-8',newline='') as f:
        for x in csv.DictReader(f,delimiter='\t'):
            start,n=int(x['start_byte']),int(x['length_bytes']);d=raw[start:start+n];require(len(d)==n and sha(d)==x['sha256'],'document hash');docs.append(d)
    require(len(docs)==pin['splits'][split]['documents'] and sum(map(len,docs))==pin['splits'][split]['text_bytes'],'split counts');return docs

def hf_train(docs,vocab,out):
    from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders,__version__
    tok=Tokenizer(models.BPE());tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True);tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=vocab,min_frequency=1,show_progress=False,initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),special_tokens=[])
    strings=[d.decode('utf-8') for d in docs];t=time.perf_counter_ns();tok.train_from_iterator(strings,trainer=trainer,length=len(strings));s=(time.perf_counter_ns()-t)/1e9
    ids=[tok.encode(d).ids for d in strings];require(all(tok.decode(i,skip_special_tokens=False)==d for i,d in zip(ids,strings)),'HF roundtrip');model=json.loads(tok.to_str());require(len(model['model']['vocab'])==vocab and len(model['model']['merges'])==vocab-256,'HF vocab');out.write_bytes(json.dumps(model,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode())
    return dict(backend='hf-bytelevel',version=__version__,training_seconds=s,documents=len(docs),input_tokens=sum(map(len,docs)),output_tokens=sum(map(len,ids)),vocab_size=vocab,merges=vocab-256,roundtrip_documents=len(docs),rayon_threads=os.environ.get('RAYON_NUM_THREADS'))

def train(build,out,docs):
    require(file_sha(MERGES)==MERGES_SHA,'frozen merges');verify_train(DATA,PIN);frozen=MERGES.read_bytes().splitlines(keepends=True);r=[];rng=random.Random(1337)
    for merges in (256,512):
        prefix=b''.join(frozen[:merges+1]);expected=sha(prefix)
        for rnd in range(WARM+RUNS):
            order=list(LABELS);rng.shuffle(order)
            for label in order:
                name=f'train_{merges}_{rnd:02d}_{label}'+('.json' if label=='hf-bytelevel' else '.tsv');p=out/name;print('TRAIN',merges,rnd,label,flush=True);t=time.perf_counter_ns()
                if label=='hf-bytelevel':row=hf_train(docs,256+merges,p)
                else:row=invoke([str(build/EXE[label]),'train',str(DATA/'train.txt'),str(DATA/'train.offsets.tsv'),str(256+merges),str(p)]+(['2'] if label=='cpu_mt' else []));require(file_sha(p)==expected,'DATA exact prefix '+label)
                row.update(round=rnd,warmup=rnd<WARM,model_file=name,model_sha256=file_sha(p),scope='train only',wall_seconds=(time.perf_counter_ns()-t)/1e9);require(row['backend']==label and row['documents']==64 and row['input_tokens']==2575039 and row['vocab_size']==256+merges and row['merges']==merges,'training identity');require(row['output_tokens']>0 and row['output_tokens']<=row['input_tokens'],'train output count');r.append(row);save(out/'training_rows.json',r)
    summary=[]
    for merges in (256,512):
        data=[x for x in r if x['merges']==merges and x['backend']!='hf-bytelevel'];require(len({x['output_tokens'] for x in data})==1,'DATA compression equality')
        for label in LABELS:
            rr=[x for x in r if x['merges']==merges and x['backend']==label and not x['warmup']];summary.append(dict(merges=merges,backend=label,training_seconds=distribution([x['training_seconds'] for x in rr]),wall_seconds=distribution([x['wall_seconds'] for x in rr]),model_hashes=sorted({x['model_sha256'] for x in rr}),output_tokens=sorted({x['output_tokens'] for x in rr})))
    prior=json.loads((ROOT/'docs/evidence/F10_T03B_validation.json').read_text())['bpe'];save(out/'training_summary.json',dict(new=summary,prior_768=prior,prior_768_scope='accepted previous session; not rerun or pooled'))

def capture_ids(path,lengths,docs,exp):
    raw=path.read_bytes();require(len(raw)==2*sum(lengths) and len(lengths)==len(docs),'capture extent');ids=array('H');ids.frombytes(raw)
    if sys.byteorder!='little':ids.byteswap()
    i=0
    for n,d in zip(lengths,docs):require(n>0 and decode(list(ids[i:i+n]),exp)==d,'DATA full document roundtrip');i+=n
    return sha(raw)

def encoding(build,out,docs):
    from tokenizers import Tokenizer
    # Only train receives fit; held-out documents are never used by the tokenizer trainer.
    hf_model=out/'hf_encoding_1024.json';save(out/'hf_encoding_fit.json',hf_train(docs['train'],1024,hf_model));tok=Tokenizer.from_file(str(hf_model));exp=expansions(read_merges(MERGES));rows=[]
    for split in SPLITS:
        expected=None;lengths=None
        for label in ('cpu_seq','cpu_mt','cuda_opt','hf-bytelevel'):
            print('ENCODE',split,label,flush=True);p=out/f'encode_{split}_{label}.u16'
            if label!='hf-bytelevel':
                row=invoke([str(build/'data_f10_encode'),label,str(MERGES),str(DATA/(split+'.txt')),str(DATA/(split+'.offsets.tsv')),str(p),'12']);h=capture_ids(p,row['lengths'],docs[split],exp)
                if expected is None:expected=h;lengths=row['lengths']
                require(h==expected and row['lengths']==lengths,'CPU/MT/CUDA IDs exact')
            else:
                strings=[d.decode('utf-8') for d in docs[split]];times=[];first=None
                for rnd in range(WARM+RUNS):
                    t=time.perf_counter_ns();ids=[x.ids for x in tok.encode_batch(strings)];times.append((time.perf_counter_ns()-t)/1e9)
                    require(all(tok.decode(x,skip_special_tokens=False)==d for x,d in zip(ids,strings)),'HF document roundtrip')
                    if first is None:first=ids
                    else:require(first==ids,'HF deterministic encoding')
                a=array('H',(t for doc in first for t in doc));
                if sys.byteorder!='little':a.byteswap()
                p.write_bytes(a.tobytes());h=file_sha(p);row=dict(input_bytes=sum(map(len,docs[split])),documents=len(strings),rounds=times,lengths=list(map(len,first)))
            require(row['input_bytes']==sum(map(len,docs[split])) and row['documents']==len(docs[split]) and len(row['rounds'])==12,'encoding identity');row.update(backend=label,split=split,capture=p.name,capture_sha256=h,output_tokens=sum(row['lengths']),measured_seconds=distribution(row['rounds'][WARM:]),bytes_per_second=distribution([row['input_bytes']/t for t in row['rounds'][WARM:]]));rows.append(row);save(out/'encoding_rows.json',rows)
    summary=[]
    for label in ('cpu_seq','cpu_mt','cuda_opt','hf-bytelevel'):
        rr=[x for x in rows if x['backend']==label];times=[sum(x['rounds'][i] for x in rr) for i in range(WARM,WARM+RUNS)];n=sum(x['input_bytes'] for x in rr);require(n==2861180 and sum(x['documents'] for x in rr)==71,'full corpus');summary.append(dict(backend=label,documents=71,input_bytes=n,output_tokens=sum(x['output_tokens'] for x in rr),split_aggregate_seconds=distribution(times),split_aggregate_bytes_per_second=distribution([n/t for t in times])))
    save(out/'encoding_summary.json',dict(groups=summary,scope='sum of independently timed train/val/test passes; DATA includes copy/host-ready IDs, HF different pretokenization; output serialization and independent roundtrip outside time'))

def audit_serving(x,baseline,c):
    slots=c;n=c*6;tokens=c*44;require((x['backend'],x['policy'],x['clients'],x['slots'],x['warmups'],x['runs'],x['requests_per_client'],x['closed'])==('cuda-batch','continuous',c,c,2,10,6,True),'serving identity');require(len(x['rounds'])==12,'round count');times=[];lat=[];ttft=[];itl=[];hist=[0]*(slots+1);max_peak=0
    for k,r in enumerate(x['rounds']):
        m=r['metrics'];e=r['elapsed_ns'];require(r['round']==k and r['warmup']==(k<2) and e>0,'round identity');require(m['accepted']==m['succeeded']==n and m['failed']==m['rejected']==m['active']==m['queued']==0 and m['cache_bytes']==slots*3164160 and m['generated_tokens']==tokens,'server counts and memory');require(1<=m['peak_active_cumulative']<=m['peak_outstanding_cumulative']<=c,'server peaks');max_peak=max(max_peak,m['peak_active_cumulative']);seen=set();ids=set();widths=[0]*(slots+1);require(len(r['rows'])==n,'request count')
        for row in r['rows']:
            i,j=row['client'],row['request'];case=(i+j)%3;require(0<=i<c and 0<=j<6 and (i,j) not in seen and row['case']==case and 0<=row['slot']<slots,'request identity');seen.add((i,j));ids.add(row['id']);require(all(row[f]==baseline[case][f] for f in FIELDS),'isolated baseline mismatch');a,b,d,t=(row[f] for f in ('client_ns','queue_ns','service_ns','ttft_ns'));gaps=row['itl_ns'];ws=row['decode_batch_sizes'];require(0<a<=e and 0<=b<=t and b+d<=a and t+sum(gaps)<=b+d and len(gaps)==len(ws)==len(row['generated_ids'])-1,'latency conservation')
            for w in ws:require(1<=w<=slots,'decode width');widths[w]+=1
            if k>=2:lat.append(a);ttft.append(t);itl.extend(gaps)
        h=m['decode_histogram'];require(ids==set(range(k*n+1,(k+1)*n+1)) and len(h)==slots+1 and h[0]==0 and widths==[i*t for i,t in enumerate(h)] and sum(widths)==tokens-n,'histogram/IDs conservation')
        if k>=2:times.append(e);hist=[a+b for a,b in zip(hist,h)]
    maximum=max(i for i,v in enumerate(hist) if v);return dict(clients=c,configured_slots=slots,peak_active=max_peak,max_measured_decode_width=maximum,decode_histogram=hist,measured_requests=n*10,measured_tokens=tokens*10,cache_bytes=slots*3164160,tokens_per_second=distribution([tokens*1e9/e for e in times]),wave_ms=distribution([e/1e6 for e in times]),latency=dist(lat),ttft=dist(ttft),itl=dist(itl))

def serving(build,out):
    weights=ARTIFACTS/'trained/weights.bin';merges=read_merges(MERGES);exp=expansions(merges);baseline=[]
    for prompt,count,mode,seed in CASES:
        cmd=args(build/'data_generate',weights,MERGES,'cuda-opt',prompt.encode(),count,mode);cmd[cmd.index('--seed')+1]=str(seed);x=invoke(cmd);audit_baseline(x,(prompt,count,mode,seed),'cuda-opt',merges,exp);baseline.append(x)
    save(out/'server_baseline.json',baseline);summary=[]
    for c in (1,4,16,64):
        print('SERVE',c,flush=True);p=out/f'server_{c}.json';cmd=[str(build/'data_f10_server_benchmark'),'server',str(weights),str(MERGES),'cuda-batch',str(c),'continuous','2','10'];res=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=1200);p.write_text(res.stdout,encoding='utf-8');summary.append(audit_serving(json.loads(res.stdout),baseline,c));save(out/'server_summary.json',summary)
    require(summary[-1]['max_measured_decode_width']==64,'B64 configured but no true measured width 64')

def kernels(build,out):
    weights=ARTIFACTS/'trained/weights.bin';p=out/'kernel_events.csv'
    with p.open('w') as f:subprocess.run([str(build/'data_f10_kernel_events'),str(weights)],stdout=f,check=True,timeout=1200)
    with p.open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==540,'kernel row count');summary=[]
    for op in ('qkv','fc1','fc2'):
        for n in (1,8,32,128,512):
            for label in ('cpu_mt','cuda_naive','cuda_opt'):
                rr=[x for x in rows if (x['operation'],int(x['n']),x['backend'])==(op,n,label)];require(len(rr)==12 and sorted(int(x['round']) for x in rr)==list(range(12)) and all(int(x['warmup'])==(int(x['round'])<2) for x in rr),'kernel identity');rr=[x for x in rr if x['warmup']=='0'];summary.append(dict(operation=op,n=n,backend=label,host_ms=distribution([float(x['host_ms']) for x in rr]),device_ms=distribution([float(x['device_ms']) for x in rr]) if label!='cpu_mt' else None,max_abs=max(float(x['max_abs']) for x in rr)))
    crosses=[]
    for op in ('qkv','fc1','fc2'):
        for label in ('cuda_naive','cuda_opt'):
            s=lambda n,b:next(x['host_ms']['median'] for x in summary if (x['operation'],x['n'],x['backend'])==(op,n,b));ratios=[dict(n=n,cpu_mt_over_gpu=s(n,'cpu_mt')/s(n,label)) for n in (1,8,32,128,512)];crosses.append(dict(operation=op,backend=label,ratios=ratios,observed_brackets=[[a['n'],b['n']] for a,b in zip(ratios,ratios[1:]) if (a['cpu_mt_over_gpu']-1)*(b['cpu_mt_over_gpu']-1)<=0]))
    save(out/'kernel_summary.json',dict(groups=summary,host_ready_crossovers=crosses,scope='CUDA events around resident linear call (includes stream interval, not CUPTI kernel sum); host wall includes activation H2D/D2H and output allocation, excludes resident weight upload'))
