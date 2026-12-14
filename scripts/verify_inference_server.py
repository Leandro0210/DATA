"""Validate concurrent real inference against isolated CLI and independent BPE/sampling."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from verify_generation import (ROOT, ARTIFACTS, MERGES, MERGES_SHA, CPU, GPU, read_merges,
                               encode, expansions, decode, args, invoke, inputs, require, file_sha, sha)
from verify_sampling import probabilities, uniforms, select
from verify_request_server import prior as prior_bundle

CASES=(("La selección boliviana de fútbol",6,(0,0,1),1337),
       ("La selección boliviana de fútbol",6,(.8,40,.9),1338),
       ("Fútbol\nBolivia 🇧🇴",4,(1,0,.9),1339),
       ("Bolivia",0,(0,0,1),1340))
CLIENTS=(1,4,16)
FIELDS=('prompt_ids','generated_ids','continuation_hex','position','stop_reason')
ADDITIONS=('include/data/inference_engine.hpp','src/server/inference_engine.cpp',
           'src/server/inference_server_probe.cpp','scripts/verify_inference_server.py',
           'tests/unit/test_inference_server_reference.py')
PIN='docs/evidence/F09_T01_validation.json'
SOURCES=('CMakeLists.txt','include/data/request_server.hpp','src/server/request_server.cpp',
         'include/data/generation.hpp','src/inference/generation.cpp','src/inference/generate_cli.cpp',*ADDITIONS)

def source_pins():
    return {n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES}

def prior(allow_missing=False):
    missing=prior_bundle(allow_missing)
    old=json.loads((ROOT/PIN).read_text(encoding='utf-8'))['source_sha256_lf']
    for n,h in old.items():
        raw=(ROOT/n).read_bytes().replace(b'\r\n',b'\n')
        if n=='CMakeLists.txt':
            marker=b'\n# F09-T02:';require(raw.count(marker)==1,'CMake suffix marker');raw=raw.split(marker,1)[0]
        require(sha(raw)==h,'F09-T01 source drift '+n)
    print('PASS: 5 F09-T01 source pins including CMake prefix')
    return missing

def audit_baseline(row,case,backend,merges,exp):
    prompt,count,mode,seed=case;raw=prompt.encode('utf-8');ids=encode(raw,merges)
    require(row['backend']==backend and row['prompt_hex']==raw.hex() and row['prompt_ids']==ids and decode(ids,exp)==raw,'baseline prompt')
    n=min(count,256-len(ids)+1);require(len(ids)<=256 and len(ids)>0,'context')
    require(len(row['generated_ids'])==len(row['logits'])==n and row['position']==(len(ids)+n-1 if n else 0),'baseline position/count')
    require(row['stop_reason']==('context_limit' if n<count else 'max_new_tokens'),'baseline stop')
    require(decode(row['generated_ids'],exp).hex()==row['continuation_hex'],'baseline bytes')
    for logits,t,u in zip(row['logits'],row['generated_ids'],uniforms(seed,n)):
        require(len(logits)==1024 and all(math.isfinite(v) for v in logits),'baseline finite logits')
        d=probabilities(logits,*mode);require(t==(d[0][0] if mode[0]==0 else select(d,u)),'baseline sampling')
    return n

def audit_probe(probe,baseline,backend,clients):
    require(probe['backend']==backend and probe['clients']==clients,'probe identity')
    m=probe['metrics'];require(m==dict(accepted=2*clients+2,succeeded=2*clients+1,failed=1,rejected=0,peak_outstanding=m['peak_outstanding'],queued=0,active=0,accepting=False),'metrics')
    require(type(m['peak_outstanding']) is int and 1<=m['peak_outstanding']<=clients,'peak')
    expected={(i,r):(i+r)%4 for i in range(clients) for r in range(2)};expected[(clients,0)]=0
    seen=set();ids=set();tokens=0
    require(probe['failed_id']==2*clients+1,'failed id')
    for row in probe['rows']:
        key=(row['client'],row['round']);require(key in expected and key not in seen and row['case']==expected[key],'request schedule');seen.add(key)
        i=row['id'];require(type(i) is int and i not in ids,'duplicate id');ids.add(i)
        if key==(clients,0):require(i==2*clients+2,'recovery id')
        for field in FIELDS:require(row[field]==baseline[row['case']][field],'isolated response mismatch '+field)
        for field in ('queue_ns','service_ns'):require(type(row[field]) is int and row[field]>=0,'timing')
        tokens+=len(row['generated_ids'])
    require(seen==set(expected) and ids==set(range(1,2*clients+3))-{probe['failed_id']},'missing responses')
    return tokens

def audit(report,merges_path,synthetic=False):
    require(report['task']=='F09-T02' and report['synthetic_tokenizer']==synthetic and report['merges_sha256']==file_sha(merges_path),'report identity')
    require(synthetic or file_sha(merges_path)==MERGES_SHA,'real tokenizer pin')
    require(report['source_sha256_lf']==source_pins(),'source pins')
    require(report['artifact_sha256']==inputs(ARTIFACTS),'frozen artifacts')
    backends=tuple(report['backends']);require(backends in (CPU,GPU),'backend list')
    merges=read_merges(merges_path);exp=expansions(merges);total=0;sampled=0;requests=0
    require(set(report['isolated'])==set(backends),'isolated backends')
    seen=set()
    for backend in backends:
        baseline=report['isolated'][backend];require(len(baseline)==len(CASES),'isolated cases')
        for row,case in zip(baseline,CASES):sampled+=audit_baseline(row,case,backend,merges,exp)
        if not synthetic:
            g=json.loads((ARTIFACTS/'trained/generation.json').read_text(encoding='utf-8'))
            require(baseline[0]['generated_ids']==g['generated_ids'][:6] and baseline[0]['prompt_ids']==g['prompt_ids'],'frozen greedy prefix')
        for probe in report['probes']:
            if probe['backend']!=backend:continue
            c=probe['clients'];require(c in CLIENTS and (backend,c) not in seen,'probe schedule');seen.add((backend,c))
            total+=audit_probe(probe,baseline,backend,c);requests+=len(probe['rows'])
    require(seen=={(b,c) for b in backends for c in CLIENTS} and len(report['probes'])==len(seen),'missing probe')
    require((requests,total,sampled,len(seen))==(report['successful_requests'],report['generated_ids'],report['isolated_sampled_ids'],report['failed_requests']),'summary')
    print(f'PASS: {requests} successful server requests, {len(seen)} expected failures, {total} generated IDs matched isolated CLI; {sampled} isolated IDs independently verified')
    return requests,total,sampled

def verify(build,merges_path,backends,synthetic):
    missing=prior(synthetic);pins=inputs(ARTIFACTS);require(synthetic or file_sha(merges_path)==MERGES_SHA,'real merges required')
    suffix='.exe' if platform.system()=='Windows' else '';exe=build/('data_inference_server_probe'+suffix);cli=build/('data_generate'+suffix)
    weights=ARTIFACTS/'trained/weights.bin';isolated={};probes=[]
    for backend in backends:
        isolated[backend]=[]
        for prompt,count,mode,seed in CASES:
            cmd=args(cli,weights,merges_path,backend,prompt.encode('utf-8'),count,mode);cmd[cmd.index('--seed')+1]=str(seed)
            isolated[backend].append(invoke(cmd))
        for c in CLIENTS:
            probe=invoke([str(exe),str(weights),str(merges_path),backend,str(c)]);audit_probe(probe,isolated[backend],backend,c);probes.append(probe)
            print(f'PASS: {backend} {c} clients, {len(probe["rows"])} successful, 1 expected failure; peak {probe["metrics"]["peak_outstanding"]}',flush=True)
    report=dict(task='F09-T02',schema_version=1,platform=platform.platform(),synthetic_tokenizer=synthetic,merges_sha256=file_sha(merges_path),artifact_sha256=pins,source_sha256_lf=source_pins(),missing=missing,backends=list(backends),isolated=isolated,probes=probes,executable_sha256={exe.name:file_sha(exe),cli.name:file_sha(cli)},successful_requests=sum(len(p['rows']) for p in probes),failed_requests=len(probes),generated_ids=sum(len(r['generated_ids']) for p in probes for r in p['rows']),isolated_sampled_ids=sum(len(r['generated_ids']) for b in isolated.values() for r in b))
    audit(report,merges_path,synthetic);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--merges',type=Path,default=MERGES);p.add_argument('--synthetic',action='store_true');p.add_argument('--cuda',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--verify-report',type=Path);a=p.parse_args()
    require(bool(a.out)!=bool(a.verify_report),'provide output or report')
    if a.verify_report:audit(json.loads(a.verify_report.read_text(encoding='utf-8')),a.merges,a.synthetic);return
    require(not a.out.exists(),'report exists');r=verify(a.build_dir.resolve(),a.merges.resolve(),GPU if a.cuda else CPU,a.synthetic)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,allow_nan=False,separators=(',',':'));f.write('\n')
if __name__=='__main__':main()
