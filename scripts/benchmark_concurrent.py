"""Closed-loop inference workload and isolated mutex/atomic counter benchmark."""
import argparse
import json
import platform
import statistics
from pathlib import Path
from verify_continuous import CASES, CLIENTS
from verify_inference_server import audit_baseline, FIELDS
from verify_generation import ROOT, ARTIFACTS, MERGES, MERGES_SHA, read_merges, expansions, args, invoke, inputs, require, file_sha, sha

PIN='docs/evidence/F09_T03_validation.json'
MARKER=b'\n# F09-T04:'
SOURCES=('CMakeLists.txt','src/server/concurrent_benchmark.cpp','scripts/benchmark_concurrent.py','tests/unit/test_concurrent_benchmark.py')
POLICIES=('fifo','static','continuous')
CASES=CASES[:3]
REQUESTS=6
UPDATES=50000
CONTROLS={'smoke':('cpu-seq',1,1),'formal':('cuda-batch',2,10)}

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def prior(allow_missing=False):
    pins=read(ROOT/PIN)['bundle_members_sha256'];require(len(pins)==274,'prior bundle count');missing=[]
    for n,h in pins.items():
        p=ROOT/n;require(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
        if not p.is_file():
            require(allow_missing and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
        b=p.read_bytes()
        if n=='CMakeLists.txt':
            b=b.replace(b'\r\n',b'\n');require(b.count(MARKER)==1,'CMake marker');b=b.split(MARKER,1)[0]
        if sha(b)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in b,'binary drift '+n)
        lf=b.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior member drift '+n)
    print(f'PASS: {len(pins)-len(missing)}/274 prior members, CMake prefix preserved; {len(missing)} missing');return missing

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}
def integer(x):return type(x) is int and x>=0
def percentile(a,p):
    a=sorted(a);require(bool(a) and 0<=p<=1,'percentile input');i=(len(a)-1)*p;j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
def dist(a):return {k:percentile(a,p)/1e6 for k,p in [('p50_ms',.5),('p95_ms',.95),('p99_ms',.99)]}
def order():return [(c,POLICIES[(i+j)%3]) for i,c in enumerate(CLIENTS) for j in range(3)]

def audit_server(x,baseline,backend,c,policy,warm,runs):
    slots=1 if policy=='fifo' else 4;n=c*REQUESTS;tokens=c*44
    require((x['backend'],x['policy'],x['clients'],x['slots'],x['warmups'],x['runs'],x['requests_per_client'],x['closed'])==(backend,policy,c,slots,warm,runs,REQUESTS,True),'server identity')
    require(len(x['rounds'])==warm+runs,'round count');measured=[];lat=[];ttft=[];itl=[];queue=[];hist=[0]*(slots+1);refills=0;peaks=[0,0]
    for k,r in enumerate(x['rounds']):
        e=r['elapsed_ns'];m=r['metrics'];require(r['round']==k and r['warmup'] is (k<warm) and integer(e) and e>0,'round identity')
        require(all(integer(m[t]) for t in ('accepted','succeeded','failed','rejected','active','queued','cache_bytes','generated_tokens','refills','slot_reuses','peak_active_cumulative','peak_outstanding_cumulative')),'metrics integers')
        require(m['accepted']==m['succeeded']==n and m['failed']==m['rejected']==m['active']==m['queued']==0 and m['cache_bytes']==slots*3164160 and m['generated_tokens']==tokens,'round metrics')
        require(peaks[0]<=m['peak_active_cumulative']<=min(c,slots) and peaks[1]<=m['peak_outstanding_cumulative']<=c and 1<=m['peak_active_cumulative']<=m['peak_outstanding_cumulative'],'peak metrics');peaks=[m['peak_active_cumulative'],m['peak_outstanding_cumulative']]
        require(m['refills']<=n and m['slot_reuses']<=n and (policy=='continuous' or m['refills']==0),'admission metrics')
        require(len(r['rows'])==n,'response count');seen=set();ids=set();widths=[0]*(slots+1);per_client=[0]*c
        for row in r['rows']:
            i,j=row['client'],row['request'];require(integer(i) and integer(j) and i<c and j<REQUESTS and (i,j) not in seen,'request schedule');seen.add((i,j));case=(i+j)%3;require(row['case']==case,'case')
            require(integer(row['id']) and row['id'] not in ids and integer(row['slot']) and row['slot']<slots,'id/slot');ids.add(row['id'])
            require(all(row[f]==baseline[case][f] for f in FIELDS),'response differs from isolated baseline')
            a,b,d,t=(row[f] for f in ('client_ns','queue_ns','service_ns','ttft_ns'));gaps=row['itl_ns'];ws=row['decode_batch_sizes'];length=len(row['generated_ids'])
            require(all(integer(z) for z in (a,b,d,t,*gaps)) and 0<a<=e and b+d<=a and b<=t and t+sum(gaps)<=b+d and len(gaps)==len(ws)==length-1,'timing conservation')
            per_client[i]+=a
            for w in ws:require(integer(w) and 1<=w<=slots,'decode width');widths[w]+=1
            if k>=warm:lat.append(a);ttft.append(t);itl.extend(gaps);queue.append(b)
        require(ids==set(range(k*n+1,(k+1)*n+1)) and all(t<=e for t in per_client),'unique IDs / closed-loop timing')
        h=m['decode_histogram'];require(len(h)==slots+1 and h[0]==0 and all(integer(t) for t in h) and widths==[i*t for i,t in enumerate(h)] and sum(widths)==tokens-n,'histogram conservation')
        if k>=warm:
            measured.append(e);hist=[a+b for a,b in zip(hist,h)];refills+=m['refills']
    mean=sum(i*x for i,x in enumerate(hist))/sum(hist)
    return dict(backend=backend,clients=c,policy=policy,slots=slots,measured_requests=n*runs,measured_tokens=tokens*runs,median_wave_ms=statistics.median(measured)/1e6,median_tokens_s=statistics.median(tokens*1e9/e for e in measured),median_requests_s=statistics.median(n*1e9/e for e in measured),latency=dist(lat),ttft=dist(ttft),itl=dist(itl),queue=dist(queue),mean_decode_batch=mean,decode_occupancy=mean/slots,decode_histogram=hist,refills=refills,cache_bytes=slots*3164160,peak_active_cumulative=peaks[0],peak_outstanding_cumulative=peaks[1])

def audit_counters(x,c,warm,runs):
    require((x['clients'],x['updates_per_client'],x['warmups'],x['runs'])==(c,UPDATES,warm,runs) and len(x['rows'])==2*(warm+runs),'counter identity')
    times={'mutex':[],'atomic':[]}
    for i,r in enumerate(x['rows']):
        k,j=divmod(i,2);mode=('mutex','atomic')[(k+j)%2];require(r['round']==k and r['warmup'] is (k<warm) and r['mode']==mode and r['count']==c*UPDATES and integer(r['elapsed_ns']) and r['elapsed_ns']>0,'counter row')
        if k>=warm:times[mode].append(r['elapsed_ns'])
    m,a=(statistics.median(times[k]) for k in ('mutex','atomic'))
    return dict(clients=c,mutex_ns_per_update=m/(c*UPDATES),atomic_ns_per_update=a/(c*UPDATES),speedup=m/a,measured_updates_per_mode=c*UPDATES*runs)

def audit(report,merges,synthetic=False):
    require(report['task']=='F09-T04' and report['schema_version']==1 and report['synthetic'] is synthetic and report['merges_sha256']==file_sha(merges) and (synthetic or file_sha(merges)==MERGES_SHA),'report identity')
    require(report['source_sha256_lf']==source_pins() and report['artifact_sha256']==inputs(ARTIFACTS),'source/artifact pins')
    require(report['mode'] in CONTROLS,'mode');backend,warm,runs=CONTROLS[report['mode']];require(not synthetic or backend=='cpu-seq','synthetic GPU not allowed')
    ref='cuda-opt' if backend=='cuda-batch' else backend;mer=read_merges(merges);exp=expansions(mer);baseline=report['baseline'];require(len(baseline)==3,'baseline count')
    sampled=sum(audit_baseline(row,case,ref,mer,exp) for row,case in zip(baseline,CASES));require(sampled==22,'baseline token count')
    if not synthetic:
        frozen=read(ARTIFACTS/'trained/generation.json');require(baseline[0]['prompt_ids']==frozen['prompt_ids'] and baseline[0]['generated_ids']==frozen['generated_ids'][:12],'frozen greedy')
    require(len(report['server'])==9 and len(report['counters'])==3,'complete schedule')
    summaries=[audit_server(x,baseline,backend,c,p,warm,runs) for x,(c,p) in zip(report['server'],order())];counters=[audit_counters(x,c,warm,runs) for x,c in zip(report['counters'],CLIENTS)]
    summary=dict(server=summaries,counters=counters,measured_requests=sum(x['measured_requests'] for x in summaries),measured_tokens=sum(x['measured_tokens'] for x in summaries),all_requests=sum(x['measured_requests'] for x in summaries)*(warm+runs)//runs,all_tokens=sum(x['measured_tokens'] for x in summaries)*(warm+runs)//runs,baseline_sampled=sampled)
    require(report.get('summary',summary)==summary,'summary drift');return summary

def run(build,merges,mode,synthetic):
    missing=prior(synthetic);require(synthetic or file_sha(merges)==MERGES_SHA,'real tokenizer');backend,warm,runs=CONTROLS[mode];ref='cuda-opt' if backend=='cuda-batch' else backend;weights=ARTIFACTS/'trained/weights.bin';suffix='.exe' if platform.system()=='Windows' else '';exe=build/('data_concurrent_benchmark'+suffix);cli=build/('data_generate'+suffix)
    r=dict(task='F09-T04',schema_version=1,mode=mode,synthetic=synthetic,platform=platform.platform(),merges_sha256=file_sha(merges),source_sha256_lf=source_pins(),artifact_sha256=inputs(ARTIFACTS),missing=missing,executable_sha256={x.name:file_sha(x) for x in (exe,cli)},baseline=[],server=[],counters=[])
    for prompt,count,opts,seed in CASES:
        cmd=args(cli,weights,merges,ref,prompt.encode(),count,opts);cmd[cmd.index('--seed')+1]=str(seed);r['baseline'].append(invoke(cmd))
    for c,p in order():
        x=invoke([str(exe),'server',str(weights),str(merges),backend,str(c),p,str(warm),str(runs)]);s=audit_server(x,r['baseline'],backend,c,p,warm,runs);r['server'].append(x);print(f'PASS: {backend} {c} clients {p}: {s["median_tokens_s"]:.3f} tokens/s, p95={s["latency"]["p95_ms"]:.3f} ms, mean batch={s["mean_decode_batch"]:.3f}',flush=True)
    for c in CLIENTS:
        x=invoke([str(exe),'counters',str(c),str(UPDATES),str(warm),str(runs)]);r['counters'].append(x);s=audit_counters(x,c,warm,runs);print(f'PASS: {c} clients counter atomic speedup {s["speedup"]:.3f}x',flush=True)
    r['summary']=audit(r,merges,synthetic);return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--merges',type=Path,default=MERGES);p.add_argument('--synthetic',action='store_true');p.add_argument('--mode',choices=CONTROLS,default='smoke');p.add_argument('--out',type=Path);p.add_argument('--verify-report',type=Path);a=p.parse_args();require(bool(a.out)!=bool(a.verify_report),'provide output or report')
    if a.verify_report:
        r=read(a.verify_report);require('summary' in r,'missing summary');s=audit(r,a.merges,a.synthetic)
    else:
        require(not a.out.exists(),'report exists');r=run(a.build_dir.resolve(),a.merges.resolve(),a.mode,a.synthetic);a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,allow_nan=False,separators=(',',':'));f.write('\n')
        s=r['summary']
    print(f'PASS: {s["measured_requests"]} measured requests, {s["measured_tokens"]} measured tokens; {s["all_requests"]} total requests, {s["all_tokens"]} matching IDs, {s["baseline_sampled"]} independently sampled baseline IDs')
if __name__=='__main__':main()
