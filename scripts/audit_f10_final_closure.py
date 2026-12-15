"""Read-only audit of accepted F10 final evidence. No GPU or third-party dependencies."""
import argparse,csv,hashlib,io,json,math,statistics,sys,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE='docs/evidence/DATA_F10_T04BFinal_ColabEvidence.zip'
PIN='docs/evidence/F10_T04BFinal_validation.json'
EXPECTED='a233fb4eb05c16d2244b1927a73ca9aa46c724d65778855e99dd240a95e0f891'
BASE='3cc921ecc6006d20ac89ad82815009b4e244e7fe'
LABELS=('cpu_seq','cpu_mt','cuda_naive','cuda_opt','hf-bytelevel')
SPLITS=('train','val','test')
def require(x,msg):
    if not x: raise ValueError(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if type(a) is float or type(b) is float:return isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b
def dist(x):
    require(len(x)==10 and all(math.isfinite(v) and v>0 for v in x),'formal sample count/finite')
    q=statistics.quantiles(x,n=20,method='inclusive');return dict(median=statistics.median(x),min=min(x),max=max(x),p05=q[0],p95=q[-1])
def quant(x):
    a=sorted(x)
    def q(p):
        i=(len(a)-1)*p;lo=int(i);hi=min(lo+1,len(a)-1);return (a[lo]+(a[hi]-a[lo])*(i-lo))/1e6
    return {k:q(p) for k,p in [('p50_ms',.5),('p95_ms',.95),('p99_ms',.99)]}
def audit(path):
    digest=sha(path.read_bytes());require(digest==EXPECTED,'unexpected archive SHA-256')
    with zipfile.ZipFile(path) as z:
        names=z.namelist();require(len(names)==len(set(names))==169 and z.testzip() is None,'ZIP integrity')
        j=lambda n:json.loads(z.read(n));m=j('evidence_manifest.json');require(set(m)==set(names)-{'evidence_manifest.json'} and all(sha(z.read(n))==h for n,h in m.items()),'evidence manifest')
        status=j('run_status.json');bundle=j('COLAB_BUNDLE_MANIFEST.json');require(status['status']=='pass' and set(status['stages'])=={'bpe_training','bpe_encoding','server_batch','kernel_events'} and all(x['status']=='PASS' for x in status['stages'].values()),'stages');require(len(status['commands'])==12 and all(x['exit_code']==0 for x in status['commands']),'commands');require(bundle['git_head']==BASE and bundle['branch']=='feature/f10-final-coverage' and len(bundle['files'])==status['bundle_members']==344 and sha(z.read('COLAB_BUNDLE_MANIFEST.json'))==status['bundle_manifest_sha256'],'bundle manifest');require('100% tests passed, 0 tests failed out of 24' in z.read('ctest.log').decode() and 'Ran 4 tests' in z.read('python_tests.log').decode() and z.read('python_tests.log').decode().rstrip().endswith('OK'),'tests');require('Tesla T4, 7.5' in z.read('gpu.log').decode(),'GPU')
        for n,h in status['generated_sources'].items():require(sha(z.read('generated_'+n))==h,'generated source '+n)
        tr=j('bpe_training/training_rows.json');ts=j('bpe_training/training_summary.json');require(len(tr)==120,'training rows');groups=[]
        for merges in (256,512):
            own=[]
            for label in LABELS:
                rows=sorted([r for r in tr if (r['merges'],r['backend'])==(merges,label)],key=lambda r:r['round']);require([r['round'] for r in rows]==list(range(12)),'training rounds')
                for r in rows:
                    raw=z.read('bpe_training/'+r['model_file']);require(r['warmup']==(r['round']<2) and r['documents']==64 and r['input_tokens']==2575039 and r['vocab_size']==256+merges and sha(raw)==r['model_sha256'],'training identity');require(0<r['output_tokens']<=r['input_tokens'],'training count')
                    if label=='hf-bytelevel':
                        model=json.loads(raw)['model'];require(len(model['vocab'])==256+merges and len(model['merges'])==merges and r['roundtrip_documents']==64,'HF model')
                    else:
                        require(len(raw.splitlines())==merges+1,'merge rows');own.append((r['model_sha256'],r['output_tokens']))
                measured=rows[2:];groups.append(dict(merges=merges,backend=label,training_seconds=dist([r['training_seconds'] for r in measured]),wall_seconds=dist([r['wall_seconds'] for r in measured]),model_hashes=sorted({r['model_sha256'] for r in measured}),output_tokens=sorted({r['output_tokens'] for r in measured})))
            require(len(set(own))==1,'DATA training equivalence')
        require(equal(groups,ts['new']),'training summary')
        er=j('bpe_encoding/encoding_rows.json');es=j('bpe_encoding/encoding_summary.json');require(len(er)==12,'encoding rows');eg=[]
        for split,nd,nb in zip(SPLITS,(64,4,3),(2575039,139562,146579)):
            rows=[r for r in er if r['split']==split];require(len(rows)==4 and {r['backend'] for r in rows}=={'cpu_seq','cpu_mt','cuda_opt','hf-bytelevel'},'encoding coverage');own=[]
            for r in rows:
                raw=z.read('bpe_encoding/'+r['capture']);require(sha(raw)==r['capture_sha256'] and r['documents']==len(r['lengths'])==nd and r['input_bytes']==nb and r['output_tokens']==sum(r['lengths']) and len(raw)==2*r['output_tokens'] and len(r['rounds'])==12,'encoding extent');require(equal(dist(r['rounds'][2:]),r['measured_seconds']) and equal(dist([nb/t for t in r['rounds'][2:]]),r['bytes_per_second']),'encoding statistics')
                if r['backend']!='hf-bytelevel':own.append((sha(raw),tuple(r['lengths'])))
            require(len(set(own))==1,'DATA IDs and boundaries')
        for label in ('cpu_seq','cpu_mt','cuda_opt','hf-bytelevel'):
            rows=[r for r in er if r['backend']==label];times=[sum(r['rounds'][i] for r in rows) for i in range(2,12)];eg.append(dict(backend=label,documents=71,input_bytes=2861180,output_tokens=sum(r['output_tokens'] for r in rows),split_aggregate_seconds=dist(times),split_aggregate_bytes_per_second=dist([2861180/t for t in times])))
        require(equal(eg,es['groups']),'encoding summary')
        baseline=j('server_batch/server_baseline.json');ss=j('server_batch/server_summary.json');sg=[];fields=('prompt_ids','generated_ids','continuation_hex','position','stop_reason');require(len(baseline)==3,'baseline cases')
        for c in (1,4,16,64):
            x=j(f'server_batch/server_{c}.json');require((x['backend'],x['policy'],x['clients'],x['slots'],x['warmups'],x['runs'],x['requests_per_client'],x['closed'])==('cuda-batch','continuous',c,c,2,10,6,True) and len(x['rounds'])==12,'server config');hist=[0]*(c+1);times=[];lat=[];ttft=[];itl=[];peak=0;n=c*6;tokens=c*44
            for k,r in enumerate(x['rounds']):
                m=r['metrics'];e=r['elapsed_ns'];require(r['round']==k and r['warmup']==(k<2) and e>0 and m['accepted']==m['succeeded']==n and all(m[f]==0 for f in ('failed','rejected','active','queued')) and m['cache_bytes']==c*3164160 and m['generated_tokens']==tokens,'server metrics');require(len(r['rows'])==n and 1<=m['peak_active_cumulative']<=c,'server count');peak=max(peak,m['peak_active_cumulative']);ids=set();pairs=set();widths=[0]*(c+1)
                for row in r['rows']:
                    a,b=row['client'],row['request'];case=(a+b)%3;require(0<=a<c and 0<=b<6 and row['case']==case and 0<=row['slot']<c and all(row[f]==baseline[case][f] for f in fields),'server response');pairs.add((a,b));ids.add(row['id']);ws=row['decode_batch_sizes'];gaps=row['itl_ns'];require(len(ws)==len(gaps)==len(row['generated_ids'])-1 and all(1<=w<=c for w in ws),'decode widths');require(0<row['client_ns']<=e and row['queue_ns']+row['service_ns']<=row['client_ns'] and row['ttft_ns']+sum(gaps)<=row['queue_ns']+row['service_ns'],'latency conservation')
                    for w in ws:widths[w]+=1
                    if k>=2:lat.append(row['client_ns']);ttft.append(row['ttft_ns']);itl.extend(gaps)
                h=m['decode_histogram'];require(len(pairs)==n and ids==set(range(k*n+1,(k+1)*n+1)) and len(h)==c+1 and h[0]==0 and widths==[i*t for i,t in enumerate(h)] and sum(widths)==tokens-n,'server conservation')
                if k>=2:hist=[a+b for a,b in zip(hist,h)];times.append(e)
            sg.append(dict(clients=c,configured_slots=c,peak_active=peak,max_measured_decode_width=max(i for i,v in enumerate(hist) if v),decode_histogram=hist,measured_requests=n*10,measured_tokens=tokens*10,cache_bytes=c*3164160,tokens_per_second=dist([tokens*1e9/e for e in times]),wave_ms=dist([e/1e6 for e in times]),latency=quant(lat),ttft=quant(ttft),itl=quant(itl)))
        require(equal(sg,ss) and sg[-1]['max_measured_decode_width']==64,'server summary/real B64')
        kr=list(csv.DictReader(io.StringIO(z.read('kernel_events/kernel_events.csv').decode())));ks=j('kernel_events/kernel_summary.json');require(len(kr)==540,'kernel rows');kg=[]
        for op in ('qkv','fc1','fc2'):
            for n in (1,8,32,128,512):
                for label in ('cpu_mt','cuda_naive','cuda_opt'):
                    rows=sorted([r for r in kr if (r['operation'],int(r['n']),r['backend'])==(op,n,label)],key=lambda r:int(r['round']));require([int(r['round']) for r in rows]==list(range(12)) and all(int(r['warmup'])==(int(r['round'])<2) for r in rows),'kernel schedule');rows=rows[2:];require(all(0<=float(r['max_abs'])<=.001 for r in rows),'kernel recorded error');kg.append(dict(operation=op,n=n,backend=label,host_ms=dist([float(r['host_ms']) for r in rows]),device_ms=dist([float(r['device_ms']) for r in rows]) if label!='cpu_mt' else None,max_abs=max(float(r['max_abs']) for r in rows)))
        require(equal(kg,ks['groups']),'kernel summary');cross=[]
        for op in ('qkv','fc1','fc2'):
            for label in ('cuda_naive','cuda_opt'):
                get=lambda n,b:next(r['host_ms']['median'] for r in kg if (r['operation'],r['n'],r['backend'])==(op,n,b));rs=[dict(n=n,cpu_mt_over_gpu=get(n,'cpu_mt')/get(n,label)) for n in (1,8,32,128,512)];cross.append(dict(operation=op,backend=label,ratios=rs,observed_brackets=[[a['n'],b['n']] for a,b in zip(rs,rs[1:]) if (a['cpu_mt_over_gpu']-1)*(b['cpu_mt_over_gpu']-1)<=0]))
        require(equal(cross,ks['host_ready_crossovers']),'crossovers')
        return dict(task='F10-T04B-final',status='PASS',base_main=BASE,evidence_sha256=digest,evidence_members_sha256=m,bundle_members_sha256=bundle['files'],commands=12,ctest=24,python_tests=4,training=ts,encoding=es,server=ss,kernels=ks,scope='Offline audit of archived bytes, raw rows, distributions, DATA IDs, server baseline equality and recorded numerical errors; no GPU rerun. Original corpus roundtrip and numerical reference checks executed in Colab; local --repo verifies the exact corpus and input source hashes.')
def verify_repo(root,result):
    sys.path.insert(0,str(root/'scripts'))
    from package_f10_profile_colab import read_exact
    from package_f10_final_colab import all_pins
    pins=all_pins(root);files=result['bundle_members_sha256'];require(all(files[n]==h for n,h in pins.items()),'prior pins')
    neq=0
    for n,h in files.items():_,normal=read_exact(root,n,h);neq+=normal
    prior=read(root/'docs/evidence/F10_T03B_validation.json')['bpe'];require(equal(prior,result['training']['prior_768']),'768 prior accepted summary')
    # Reconstruct DATA document bytes without relying on the benchmark implementation.
    from array import array
    frozen=(root/'models/bpe/cpu_seq/merges.tsv').read_bytes();lines=frozen.splitlines(keepends=True);exp=[bytes([i]) for i in range(256)]
    for line in lines[1:]:
        i,a,b,count=map(int,line.split());require(i==len(exp) and 0<=a<i and 0<=b<i and count>0,'frozen merge row');exp.append(exp[a]+exp[b])
    require(len(exp)==1024,'frozen vocab')
    with zipfile.ZipFile(root/ARCHIVE) as z:
        tr=json.loads(z.read('bpe_training/training_rows.json'))
        for r in tr:
            if r['backend']!='hf-bytelevel':require(z.read('bpe_training/'+r['model_file'])==b''.join(lines[:r['merges']+1]),'frozen prefix '+r['model_file'])
        er=json.loads(z.read('bpe_encoding/encoding_rows.json'));base=root/'data/processed/football_small_v1'
        for split in SPLITS:
            raw=(base/(split+'.txt')).read_bytes();offs=list(csv.DictReader(io.StringIO((base/(split+'.offsets.tsv')).read_text(encoding='utf-8')),delimiter='\t'));row=next(r for r in er if r['split']==split and r['backend']=='cpu_seq');ids=array('H');ids.frombytes(z.read('bpe_encoding/'+row['capture']))
            if sys.byteorder!='little':ids.byteswap()
            at=0
            for o,n in zip(offs,row['lengths']):
                start,length=int(o['start_byte']),int(o['length_bytes']);require(b''.join(exp[t] for t in ids[at:at+n])==raw[start:start+length],'independent DATA roundtrip '+split);at+=n
            require(len(offs)==len(row['lengths']) and at==len(ids),'DATA document count')
    print(f'PASS: {len(files)}/{len(files)} original bundle members ({neq} newline-equivalent); 96 exact frozen prefixes; 71 independent DATA document roundtrips')
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=ROOT/ARCHIVE);p.add_argument('--pin',type=Path,default=ROOT/PIN);p.add_argument('--write',action='store_true');p.add_argument('--repo',action='store_true');a=p.parse_args();r=audit(a.archive)
    if a.write:a.pin.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:require(equal(read(a.pin),r),'acceptance pin mismatch')
    if a.repo:verify_repo(ROOT,r)
    print('PASS: 168 archive hashes; 120 training rows; 12 encoding groups; 6120 server responses; 540 kernel rows; actual measured B64')
if __name__=='__main__':main()
