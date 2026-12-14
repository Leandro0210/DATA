"""Audit multi-row decode and dynamic slot scheduling against isolated references."""
import argparse
import json
import math
import platform
from pathlib import Path
from verify_generation import ROOT, ARTIFACTS, MERGES, MERGES_SHA, read_merges, expansions, args, invoke, inputs, require, file_sha, sha
from verify_inference_server import audit_baseline, FIELDS

PIN='docs/evidence/F09_T02_validation.json'
SOURCES=('CMakeLists.txt','include/data/batch_backend.hpp','include/data/cuda_batch.hpp','include/data/continuous_server.hpp','src/inference/cuda_batch.cu','src/inference/batch_diagnostic.cpp','src/server/batch_backend.cpp','src/server/continuous_server.cpp','src/server/continuous_probe.cpp','tests/unit/test_continuous_server.cpp','scripts/verify_continuous.py','tests/unit/test_continuous_reference.py')
CASES=(("La selección boliviana de fútbol",12,(0,0,1),1337),("La selección boliviana de fútbol",6,(.8,40,.9),1338),("Fútbol\nBolivia 🇧🇴",4,(1,0,.9),1339),("Bolivia",0,(0,0,1),1340))
MODELS=('tiny_random','tiny_window8','trained')
CLIENTS=(1,4,16)
POLICIES=('continuous','static')

def prior(allow_missing=False):
    pins=json.loads((ROOT/PIN).read_text(encoding='utf-8'))['bundle_members_sha256'];require(len(pins)==258,'prior bundle count');missing=[]
    for n,digest in pins.items():
        f=ROOT/n;require(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe path '+n)
        if not f.is_file():
            require(allow_missing and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
        raw=f.read_bytes()
        if n=='CMakeLists.txt':
            raw=raw.replace(b'\r\n',b'\n');marker=b'\n# F09-T03:';require(raw.count(marker)==1,'CMake marker');raw=raw.split(marker,1)[0]
        if sha(raw)==digest:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in raw,'binary drift '+n)
        lf=raw.replace(b'\r\n',b'\n');require(digest in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior member drift '+n)
    print(f'PASS: {len(pins)-len(missing)}/{len(pins)} prior members; {len(missing)} missing; CMake prefix preserved')
    return missing

def source_pins():return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}

def schedule(context):
    pos=[1+i%9 for i in range(16)];out=[('prefill',i,n,1) for i,n in enumerate(pos)]
    for w in (1,2,4,8,16):
        for s in range(15,15-w,-1):pos[s]+=1;out.append(('decode',s,pos[s],w))
    out.extend([('prefill',15,context,1),('prefill',15,2,1),('reuse',15,3,2),('reuse',1,pos[1]+1,2)])
    return out

def audit_diagnostic(report,backend,model):
    cfg=json.loads((ARTIFACTS/model/'config.json').read_text(encoding='utf-8'));d=cfg['d_model'];cap=cfg['context'];v=cfg['vocab_size'];cache=16*cfg['n_layers']*d*(2*cap+cfg['conv_width']-1)*4
    require(report['backend']==backend and report['cache_bytes']==cache and report['invalid']==7,'diagnostic identity')
    expected=schedule(cap);require(len(report['rows'])==len(expected),'diagnostic schedule length');maxerr=0
    for row,key in zip(report['rows'],expected):
        require(tuple(row[k] for k in ('phase','slot','position','width'))==key,'diagnostic schedule')
        a,b=row['actual'],row['reference'];require(len(a)==len(b)==v and all(math.isfinite(x) for x in a+b),'diagnostic logits')
        require(all(abs(x-y)<=.001+.0001*abs(y) for x,y in zip(a,b)),'diagnostic tolerance');require(max(range(v),key=a.__getitem__)==max(range(v),key=b.__getitem__),'diagnostic argmax')
        maxerr=max(maxerr,max(abs(x-y) for x,y in zip(a,b)))
    return len(expected)*v,maxerr

def audit_probe(p,baseline,backend,clients,slots,policy):
    require((p['backend'],p['clients'],p['slots'],p['policy'])==(backend,clients,slots,policy),'probe identity')
    m=p['metrics'];expected={(i,j):(i+j)%4 for i in range(clients) for j in range(2)};expected[(clients,0)]=0
    require(m['accepted']==2*clients+2 and m['succeeded']==2*clients+1 and m['failed']==1 and m['rejected']==m['active']==m['queued']==0 and m['accepting'] is False,'probe metrics')
    require(1<=m['peak_active']<=slots and m['peak_active']<=m['peak_outstanding']<=2*clients and m['slot_reuses']>0 and m['cache_bytes']==slots*3164160,'slot/cache metrics')
    require(p['failed_id']==2*clients+1,'failure ID')
    seen=set();ids=set();widths=[0]*(slots+1);tokens=0
    for r in p['rows']:
        k=(r['client'],r['round']);require(k in expected and k not in seen and r['case']==expected[k],'probe request schedule');seen.add(k)
        require(r['id'] not in ids and 0<=r['slot']<slots,'unique ID/slot');ids.add(r['id'])
        if k==(clients,0):require(r['id']==2*clients+2,'recovery ID')
        for f in FIELDS:require(r[f]==baseline[r['case']][f],'response mismatch '+f)
        n=len(r['generated_ids']);tokens+=n;require(len(r['itl_ns'])==len(r['decode_batch_sizes'])==max(0,n-1),'ITL shape')
        require(all(type(x) is int and x>=0 for x in [r['queue_ns'],r['service_ns'],r['ttft_ns'],*r['itl_ns']]),'timing type')
        require((n and r['queue_ns']<=r['ttft_ns'] and r['ttft_ns']+sum(r['itl_ns'])<=r['queue_ns']+r['service_ns']) or (not n and r['ttft_ns']==0),'timing ordering')
        for w in r['decode_batch_sizes']:require(type(w) is int and 1<=w<=slots,'decode width');widths[w]+=1
    require(seen==set(expected) and ids==set(range(1,2*clients+3))-{p['failed_id']},'missing response')
    hist=m['decode_histogram'];require(len(hist)==slots+1 and hist[0]==0 and all(type(x) is int and x>=0 for x in hist),'histogram');require(widths==[i*n for i,n in enumerate(hist)],'batch histogram conservation')
    require(m['generated_tokens']==tokens,'generated count');require(m['refills_while_active']==0 if policy=='static' else m['refills_while_active']>=0,'static admission policy')
    if clients==16:require(sum(hist[2:])>0 and (policy=='static' or m['refills_while_active']>0),'multi-row execution and dynamic refill')
    return len(seen),tokens

def audit(report,merges_path,synthetic=False):
    require(report['task']=='F09-T03' and report['synthetic']==synthetic and report['merges_sha256']==file_sha(merges_path),'report identity');require(synthetic or file_sha(merges_path)==MERGES_SHA,'real tokenizer pin')
    require(report['source_sha256_lf']==source_pins() and report['artifact_sha256']==inputs(ARTIFACTS),'source/artifact pins')
    backends=tuple(report['backends']);require(backends in (('cpu-seq',),('cpu-seq','cuda-batch')),'backend schedule');require(set(report['baseline'])==set(backends),'baseline set')
    merges=read_merges(merges_path);exp=expansions(merges);checked=0;maxerr=0;success=0;tokens=0;sampled=0;seen=set();dseen=set()
    for backend in backends:
        refkind='cuda-opt' if backend=='cuda-batch' else backend;baseline=report['baseline'][backend];require(len(baseline)==4,'baseline count')
        for row,case in zip(baseline,CASES):sampled+=audit_baseline(row,case,refkind,merges,exp)
        if not synthetic:
            frozen=json.loads((ARTIFACTS/'trained/generation.json').read_text(encoding='utf-8'));require(baseline[0]['prompt_ids']==frozen['prompt_ids'] and baseline[0]['generated_ids']==frozen['generated_ids'][:12],'frozen greedy')
        for model,diag in report['diagnostics'][backend].items():
            require(model in MODELS and (backend,model) not in dseen,'diagnostic model');dseen.add((backend,model));count,err=audit_diagnostic(diag,backend,model);checked+=count;maxerr=max(maxerr,err)
        for p in report['probes']:
            if p['backend']!=backend:continue
            key=(backend,p['clients'],p['policy']);require(key not in seen and key[1] in CLIENTS and key[2] in POLICIES,'probe schedule');seen.add(key);n,t=audit_probe(p,baseline,backend,key[1],4,key[2]);success+=n;tokens+=t
    require(dseen=={(b,m) for b in backends for m in MODELS} and seen=={(b,c,p) for b in backends for c in CLIENTS for p in POLICIES} and len(report['probes'])==len(seen),'complete schedule')
    require(report['summary']==dict(success=success,failed=len(seen),tokens=tokens,sampled=sampled,logit_comparisons=checked,max_abs=maxerr),'summary drift')
    print(f'PASS: {success} successes, {len(seen)} controlled failures, {tokens} matching IDs, {sampled} independently sampled baseline IDs; {checked} diagnostic logit comparisons, max abs={maxerr:.9g}');return report['summary']

def run(build,merges,backends,synthetic):
    missing=prior(synthetic);require(synthetic or file_sha(merges)==MERGES_SHA,'real merges required');pins=inputs(ARTIFACTS);suffix='.exe' if platform.system()=='Windows' else ''
    diag,probe,cli=[build/(n+suffix) for n in ('data_batch_diagnostic','data_continuous_probe','data_generate')];report=dict(task='F09-T03',schema_version=1,synthetic=synthetic,platform=platform.platform(),merges_sha256=file_sha(merges),artifact_sha256=pins,source_sha256_lf=source_pins(),missing=missing,backends=list(backends),baseline={},diagnostics={},probes=[],executable_sha256={x.name:file_sha(x) for x in (diag,probe,cli)})
    checked=success=tokens=sampled=0;maxerr=0
    for backend in backends:
        report['diagnostics'][backend]={}
        for model in MODELS:
            data=invoke([str(diag),str(ARTIFACTS/model/'weights.bin'),backend]);n,e=audit_diagnostic(data,backend,model);report['diagnostics'][backend][model]=data;checked+=n;maxerr=max(maxerr,e);print(f'PASS: {backend} {model}: {n} logits, max abs={e:.9g}',flush=True)
        weights=ARTIFACTS/'trained/weights.bin';baseline=[];refkind='cuda-opt' if backend=='cuda-batch' else backend
        for prompt,count,mode,seed in CASES:
            cmd=args(cli,weights,merges,refkind,prompt.encode(),count,mode);cmd[cmd.index('--seed')+1]=str(seed);baseline.append(invoke(cmd));sampled+=len(baseline[-1]['generated_ids'])
        report['baseline'][backend]=baseline
        for c in CLIENTS:
            for policy in POLICIES:
                p=invoke([str(probe),str(weights),str(merges),backend,str(c),'4',policy]);n,t=audit_probe(p,baseline,backend,c,4,policy);success+=n;tokens+=t;report['probes'].append(p);print(f'PASS: {backend} {policy} {c} clients: {n} successes, {t} IDs, histogram={p["metrics"]["decode_histogram"]}, refills={p["metrics"]["refills_while_active"]}',flush=True)
    report['summary']=dict(success=success,failed=len(report['probes']),tokens=tokens,sampled=sampled,logit_comparisons=checked,max_abs=maxerr);audit(report,merges,synthetic);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--merges',type=Path,default=MERGES);p.add_argument('--synthetic',action='store_true');p.add_argument('--cuda',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--verify-report',type=Path);a=p.parse_args();require(bool(a.out)!=bool(a.verify_report),'provide output or report')
    if a.verify_report:audit(json.loads(a.verify_report.read_text(encoding='utf-8')),a.merges,a.synthetic);return
    require(not a.out.exists(),'report exists');r=run(a.build_dir.resolve(),a.merges.resolve(),('cpu-seq','cuda-batch') if a.cuda else ('cpu-seq',),a.synthetic);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,allow_nan=False,separators=(',',':'));f.write('\n')
if __name__=='__main__':main()
