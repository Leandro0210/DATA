"""Archive audit. Strict default requires real BPE, Windows report and original binaries."""
import argparse
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path
import benchmark_concurrent as v
from package_concurrent_colab import member_names
from package_continuous_colab import verify_config_members
from verify_sampling import probabilities, uniforms, select
ROOT=v.ROOT
BASE=ROOT/'docs/evidence'
need=v.require
read=v.read

def matches(raw,h,text):
    if v.sha(raw)==h:return True
    if not text or b'\0' in raw:return False
    lf=raw.replace(b'\r\n',b'\n')
    return h in (v.sha(lf),v.sha(lf.replace(b'\n',b'\r\n')))

def partial_report(r):
    need(r['task']=='F09-T04' and r['schema_version']==1 and r['mode']=='formal' and r['synthetic'] is False and r['merges_sha256']==v.MERGES_SHA and not r['missing'],'formal identity')
    need(r['source_sha256_lf']==v.source_pins() and r['artifact_sha256']==v.inputs(v.ARTIFACTS),'source/artifact pins')
    baseline=r['baseline'];need(len(baseline)==3,'baseline count');sampled=0
    for row,(prompt,count,mode,seed) in zip(baseline,v.CASES):
        ids=row['prompt_ids'];n=len(ids);need(row['backend']=='cuda-opt' and row['prompt_hex']==prompt.encode().hex() and 0<n<=256 and all(type(t) is int and 0<=t<1024 for t in ids),'prompt metadata')
        k=min(count,257-n);need(len(row['generated_ids'])==len(row['logits'])==k and row['position']==n+k-1 and row['stop_reason']==('context_limit' if k<count else 'max_new_tokens'),'baseline length');bytes.fromhex(row['continuation_hex'])
        for logits,t,u in zip(row['logits'],row['generated_ids'],uniforms(seed,k)):
            need(len(logits)==1024 and all(math.isfinite(x) for x in logits),'finite logits');d=probabilities(logits,*mode);need(t==(d[0][0] if mode[0]==0 else select(d,u)),'baseline sampling')
        sampled+=k
    frozen=read(v.ARTIFACTS/'trained/generation.json');need(sampled==22 and baseline[0]['prompt_ids']==frozen['prompt_ids'] and baseline[0]['generated_ids']==frozen['generated_ids'][:12],'frozen greedy')
    need(len(r['server'])==9 and len(r['counters'])==3,'complete schedule')
    b,w,n=v.CONTROLS['formal'];ss=[v.audit_server(x,baseline,b,c,p,w,n) for x,(c,p) in zip(r['server'],v.order())];cs=[v.audit_counters(x,c,w,n) for x,c in zip(r['counters'],v.CLIENTS)]
    s=dict(server=ss,counters=cs,measured_requests=sum(x['measured_requests'] for x in ss),measured_tokens=sum(x['measured_tokens'] for x in ss),all_requests=sum(x['measured_requests'] for x in ss)*(w+n)//n,all_tokens=sum(x['measured_tokens'] for x in ss)*(w+n)//n,baseline_sampled=sampled)
    need(s==r['summary'],'summary drift');need((s['measured_requests'],s['measured_tokens'],s['all_requests'],s['all_tokens'],s['baseline_sampled'])==(3780,27720,4536,33264,22),'formal counts');need(sum(x['measured_updates_per_mode'] for x in cs)==10500000,'counter count')
    print('PASS: 108 waves, 4536 responses / 33264 IDs, 22 sampled decisions, all summaries and 10500000 measured increments per mode recalculated (BPE partial)');return s

def check_terminal(terminal,summary=None):
    need('100% tests passed, 0 tests failed out of 15' in terminal and re.search(r'Ran 116 tests.*\n\nOK',terminal) and 'PASS: 281 files, inherited pins and full dependency closure' in terminal and terminal.count('PASS: 378 measured requests, 2772 measured tokens; 756 total requests, 5544 matching IDs, 22 independently sampled baseline IDs')==2,'Windows terminal')
    if summary is not None:
        for s in summary['server']:
            line=f"PASS: cpu-seq {s['clients']} clients {s['policy']}: {s['median_tokens_s']:.3f} tokens/s, p95={s['latency']['p95_ms']:.3f} ms, mean batch={s['mean_decode_batch']:.3f}";need(line in terminal,'Windows server terminal mismatch')
        for s in summary['counters']:need(f"PASS: {s['clients']} clients counter atomic speedup {s['speedup']:.3f}x" in terminal,'Windows counter terminal mismatch')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=read(BASE/'F09_T04_validation.json')
    v.prior(a.allow_missing_local)
    for n,h in pin['evidence_sha256'].items():need(matches((BASE/n).read_bytes(),h,n.endswith(('.txt','.json'))),'evidence hash '+n)
    with zipfile.ZipFile(BASE/'F09_T04_ColabEvidence.zip') as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==16,'archive integrity');m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'));need(m['task']=='F09-T04' and m['schema_version']==1 and m['branch']=='feature/concurrent-benchmarks' and m['git_head'].startswith('daaf2b9'),'bundle identity');need(m['files']==pin['bundle_members_sha256'] and set(m['files'])==member_names() and len(m['files'])==281,'bundle pins');verify_config_members(m['files'])
        exact=equiv=0;missing=[]
        for n,h in m['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe '+n)
            if not f.is_file():need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:exact+=1;continue
            need(matches(b,h,not n.startswith(('artifacts/','reference/upstream/','models/'))),'bundle drift '+n);equiv+=1
        need(m['files'][v.MERGES.relative_to(ROOT).as_posix()]==v.MERGES_SHA,'real tokenizer pin')
        need(all(m['files'].get((v.ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in v.inputs(v.ARTIFACTS).items()),'artifact pins')
        print(f'PASS: {exact+equiv}/281 bundle members ({exact} raw, {equiv} newline-equivalent); {len(missing)} unavailable')
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','formal','audit'];need(s['task']=='F09-T04' and s['status']=='pass' and s['bundle_manifest_sha256']==v.sha(z.read('COLAB_BUNDLE_MANIFEST.json')) and [c['name'] for c in s['commands']]==names and all(c['exit_code']==0 for c in s['commands']),'command status')
        need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment');cache=z.read('CMakeCache.txt').decode();need(all(t in cache for t in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build config');need('100% tests passed, 0 tests failed out of 24' in z.read('ctest.txt').decode() and re.search(r'Ran 116 tests.*\n\nOK',z.read('python.txt').decode()),'regression');print('PASS: T4 SM75 Release, 11 commands, 24 CTest, 116 Python')
        r=json.loads(z.read('F09_T04_concurrent_colab.json'));need(partial_report(r)==pin['colab_summary'],'formal summary pin');need(set(r['executable_sha256'])=={'data_concurrent_benchmark','data_generate'},'Colab binary names')
        if v.MERGES.is_file():need(v.audit(r,v.MERGES)==pin['colab_summary'],'strict real BPE audit');print('PASS: Colab real BPE and complete raw report audit')
        else:need(a.allow_missing_local,'real BPE required')
    local=read(BASE/'F09_T04_synthetic_linux.json');canonical=(BASE/'F08_T02_synthetic_merges.tsv').read_bytes().replace(b'\r\n',b'\n');need(v.sha(canonical)==local['merges_sha256'],'synthetic tokenizer hash')
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'merges.tsv';f.write_bytes(canonical);need(v.audit(local,f,True)==pin['cpu_summary'],'synthetic summary')
    checks=read(BASE/'F09_T04_local_checks.json');need(checks['ctest']['passed']==14 and checks['python']['passed']==116 and all(checks[k]['exit_code']==0 for k in ('ctest','python','smoke','ubsan')) and checks['ubsan']['stderr']=='','Linux checks');v.audit_counters(checks['ubsan']['counter_16_clients'],16,1,1);v.audit_server(checks['ubsan']['server_1_client'],local['baseline'],'cpu-seq',1,'continuous',1,1);print('PASS: Linux synthetic smoke and archived UBSan traces')
    terminal=(BASE/'F09_T04_windows_terminal.txt').read_text(encoding='utf-8');check_terminal(terminal);print('PASS: Windows terminal and bundle generation')
    win=BASE/'F09_T04_concurrent_windows.json'
    if win.is_file():
        w=read(win);need(w['mode']=='smoke' and w['platform'].startswith('Windows') and not w['missing'],'Windows identity');ws=v.audit(w,v.MERGES);need((ws['measured_requests'],ws['measured_tokens'],ws['all_requests'],ws['all_tokens'],ws['baseline_sampled'])==(378,2772,756,5544,22),'Windows counts');need(all(all(x[f]==y[f] for f in v.FIELDS) for x,y in zip(w['baseline'],r['baseline'])),'Windows/Colab outputs differ');need(set(w['executable_sha256'])=={'data_generate.exe','data_concurrent_benchmark.exe'},'Windows executable names')
        for n,h in w['executable_sha256'].items():need(v.file_sha(a.build_dir/n)==h,'Windows executable '+n)
        check_terminal(terminal,ws);print('PASS: Windows real BPE, sampling, raw statistics, terminal and both executable hashes')
    else:need(a.allow_missing_local,'original Windows report required');print('PARTIAL: Windows original JSON and binaries not supplied locally')
    print('F09-T04 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))
if __name__=='__main__':main()
