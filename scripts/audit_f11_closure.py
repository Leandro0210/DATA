"""Offline acceptance of F11, no dependency on Torch or GPU."""
import argparse, hashlib, json, math, statistics, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='21d017e4257160de972fb171fc58a2de73b17622'
def sha(b):return hashlib.sha256(b).hexdigest()
def need(v,s):
    if not v:raise ValueError(s)
def audit(path):
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None,'ZIP CRC')
        m=json.loads(z.read('evidence_manifest.json'));need(len(m)==33 and len(z.namelist())==34 and set(z.namelist())==set(m)|{'evidence_manifest.json'},'member set')
        for n,h in m.items():need(sha(z.read(n))==h,n)
        def read(n):return json.loads(z.read(n))
        status=read('run_status.json');need(status['source_commit']==BASE and status['status']=='PASS' and len(status["stages"])==15 and set(status['stages'].values())=={'PASS'},'status')
        for n,s in [('build_cpu_cuda.log','100% tests passed, 0 tests failed out of 15'),('build_cpu_cuda.log','100% tests passed, 0 tests failed out of 24'),('python_tests.log','Ran 149 tests'),('archive_final.log','344/344 original bundle members'),('archive_scoreboard.log','7/7 scenarios'),('regenerate_scoreboard.log','outputs generated'),('gpu.log','Tesla T4, 7.5')]:need(s in z.read(n).decode(),n)
        tm=read('tables/f10_t04/manifest.json')
        for n,h in tm.items():need(sha(z.read('tables/f10_t04/'+n))==h,'table '+n)
        summary=read('greedy50_summary.json'); raw=read('greedy50_raw.json'); rows=[];keys=set();refs={}
        for r in raw:
            p,b=r['prompt'],r['backend'];need((p,b) not in keys,'duplicate greedy');keys.add((p,b));x=r['result'];t=r['torch_ids'];a=x['logits'];ref=r['torch_logits'];need(x['backend']==b and x['prompt_hex']==p.encode().hex() and x['generated_ids']==t and len(t)==len(a)==len(ref)==50 and x['position']==len(x['prompt_ids'])+49 and x['stop_reason']=='max_new_tokens','greedy identity')
            need(p not in refs or refs[p]==(t,ref),'reference drift');refs[p]=(t,ref)
            ma=mf=0.
            for i,(u,v) in enumerate(zip(a,ref)):
                need(len(u)==len(v)==1024 and all(math.isfinite(q) for q in u+v),'logit shape')
                need(max(range(1024),key=u.__getitem__)==max(range(1024),key=v.__getitem__)==t[i],'argmax')
                for q,w in zip(u,v):
                    e=abs(q-w);ma=max(ma,e);mf=max(mf,e/(.001+.0001*abs(w)))
            need(mf<=1,'tolerance');rows.append(dict(prompt=p,backend=b,generated=50,matching_tokens=50,compared_logits=51200,max_abs=ma,max_tolerance_fraction=mf,first_difference=None))
        need(len(keys)==12 and {b for _,b in keys}=={'cpu-seq','cpu-mt','cuda-naive','cuda-opt'} and len(refs)==3,'greedy cases')
        need(summary['status']=='PASS' and summary['rows']==rows,'greedy summary')
        demo=[]; baseline={}
        for d in read('demo_live.json'):
            c=d['clients'];need(d['closed'] and d['slots']==4 and d['policy']=='continuous' and len(d['rounds'])==2,'demo identity')
            for k,w in enumerate(d['rounds']):
                m1=w['metrics'];rr=w['rows'];need(w['round']==k and w['warmup']==(k==0) and len(rr)==6*c and m1['accepted']==m1['succeeded']==6*c and m1['generated_tokens']==44*c and not any(m1[x] for x in ('failed','rejected','queued','active')),'demo counts')
                seen=set();hist=[0]*5
                for x in rr:
                    i,j=x['client'],x['request'];need(0<=i<c and 0<=j<6 and (i,j) not in seen and x['case']==(i+j)%3,'request identity');seen.add((i,j));sig=tuple(json.dumps(x[f]) for f in ('prompt_ids','generated_ids','continuation_hex','position','stop_reason'));case=x['case'];need(case not in baseline or baseline[case]==sig,'demo result mismatch');baseline[case]=sig
                    for b in x['decode_batch_sizes']:need(1<=b<=4,'width');hist[b]+=1
                need(hist==[i*x for i,x in enumerate(m1['decode_histogram'])] and sum(hist)==38*c,'demo histogram')
                if k==1:
                    lat=sorted(x['client_ns']/1e6 for x in rr);demo.append(dict(clients=c,requests=6*c,tokens=44*c,tokens_s=44*c*1e9/w['elapsed_ns'],p50_ms=statistics.median(lat),p95_lower_ms=lat[int(.95*(len(lat)-1))],peak=m1['peak_active_cumulative'],cache_bytes=m1['cache_bytes'],decode_histogram=m1['decode_histogram']))
        need([x['clients'] for x in demo]==[1,4,16],'demo client sweep')
        return dict(task='F11',source_commit=BASE,status='PASS',archive_sha256=sha(path.read_bytes()),members_sha256=m,stages=status['stages'],ctest_cpu=15,ctest_cuda=24,python_tests=149,greedy=dict(rows=rows,matching_tokens=600,compared_logits=614400,max_abs=max(x['max_abs'] for x in rows),max_tolerance_fraction=max(x['max_tolerance_fraction'] for x in rows)),demo=demo,scope='Historical tables verified from archives; no new benchmark timings. Demo waves diagnostic; video not verified.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);a=p.parse_args();r=audit(a.root/'docs/evidence/DATA_F11_ColabEvidence.zip');print('PASS: 33/33 SHA256; 15/15 stages; 15 CPU + 24 CUDA CTests; 149 Python');print('PASS: 600/600 tokens; 614400 logits; max abs',r['greedy']['max_abs']);print('PASS: 126 measured demo requests, 924 tokens, zero failures');
    if a.out:a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
