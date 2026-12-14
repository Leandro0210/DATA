"""Validate archived continuous batching evidence. Default mode requires Windows artifacts and real BPE."""
import argparse
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path
import verify_continuous as v
from verify_sampling import probabilities, uniforms, select
from package_continuous_colab import verify_config_members
ROOT=v.ROOT
BASE=ROOT/'docs/evidence'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def need(ok,msg): v.require(ok,msg)
def audit_partial(r):
    # Only for local reconstruction without real BPE; do not claim byte decoding.
    need(r['task']=='F09-T03' and r['schema_version']==1 and r['synthetic'] is False and r['merges_sha256']==v.MERGES_SHA and not r['missing'],'report identity')
    need(r['source_sha256_lf']==v.source_pins() and r['artifact_sha256']==v.inputs(v.ARTIFACTS),'report pins')
    backends=('cpu-seq','cuda-batch');need(tuple(r['backends'])==backends and set(r['baseline'])==set(r['diagnostics'])==set(backends),'backend set')
    total=tokens=sampled=checked=0;err=0;seen=set();frozen=read(v.ARTIFACTS/'trained/generation.json')
    for b in backends:
        baseline=r['baseline'][b];need(len(baseline)==4,'baseline count')
        for row,(prompt,count,mode,seed) in zip(baseline,v.CASES):
            ids=row['prompt_ids'];n=len(ids);need(row['backend']==('cuda-opt' if b=='cuda-batch' else b) and row['prompt_hex']==prompt.encode().hex() and 0<n<=256 and all(type(t) is int and 0<=t<1024 for t in ids),'prompt metadata')
            k=min(count,257-n);need(len(row['generated_ids'])==len(row['logits'])==k and row['position']==(n+k-1 if k else 0),'baseline length');need(row['stop_reason']==('context_limit' if k<count else 'max_new_tokens'),'stop reason');bytes.fromhex(row['continuation_hex'])
            for logits,t,u in zip(row['logits'],row['generated_ids'],uniforms(seed,k)):
                need(len(logits)==1024 and all(math.isfinite(x) for x in logits),'finite logits');d=probabilities(logits,*mode);need(t==(d[0][0] if mode[0]==0 else select(d,u)),'baseline sampling')
            sampled+=k
        need(baseline[0]['prompt_ids']==frozen['prompt_ids'] and baseline[0]['generated_ids']==frozen['generated_ids'][:12],'frozen greedy')
        need(set(r['diagnostics'][b])==set(v.MODELS),'models')
        for model,diag in r['diagnostics'][b].items():
            n,e=v.audit_diagnostic(diag,b,model);checked+=n;err=max(err,e)
        for p in r['probes']:
            if p['backend']!=b:continue
            key=(b,p['clients'],p['policy']);need(key not in seen and key[1] in v.CLIENTS and key[2] in v.POLICIES,'probe schedule');seen.add(key);n,t=v.audit_probe(p,baseline,b,key[1],4,key[2]);total+=n;tokens+=t
    need(seen=={(b,c,p) for b in backends for c in v.CLIENTS for p in v.POLICIES} and len(r['probes'])==len(seen),'complete schedule')
    summary=dict(success=total,failed=len(seen),tokens=tokens,sampled=sampled,logit_comparisons=checked,max_abs=err)
    need(summary==r['summary'],'summary drift');print(f'PASS: {total} successes, {tokens} matching IDs, {sampled} sampled decisions, {checked} diagnostic comparisons (BPE partial)');return summary

def audit_synthetic(r):
    raw=(BASE/'F08_T02_synthetic_merges.tsv').read_bytes();canonical=raw.replace(b'\r\n',b'\n');need(v.sha(canonical)==r['merges_sha256'],'synthetic exact LF hash')
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)/'merges.tsv';p.write_bytes(canonical);return v.audit(r,p,True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=read(BASE/'F09_T03_validation.json')
    v.prior(a.allow_missing_local)
    for n,h in pin['evidence_sha256'].items():
        raw=(BASE/n).read_bytes();lf=raw.replace(b'\r\n',b'\n');need(h in (v.sha(raw),v.sha(lf),v.sha(lf.replace(b'\n',b'\r\n'))) if n.endswith(('.txt','.json')) else v.sha(raw)==h,'evidence hash '+n)
    with zipfile.ZipFile(BASE/'F09_T03_ColabEvidence.zip') as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==30,'archive integrity');m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'));need(m['task']=='F09-T03' and m['branch']=='feature/continuous-batching' and m['git_head'].startswith('ad8da67'),'bundle identity');need(m['files']==pin['bundle_members_sha256'] and len(m['files'])==274,'bundle pins');verify_config_members(m['files'])
        raw=lf=0;missing=[]
        for n,h in m['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe path')
            if not f.is_file():
                need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:raw+=1;continue
            need(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in b,'binary drift '+n);t=b.replace(b'\r\n',b'\n');need(h in (v.sha(t),v.sha(t.replace(b'\n',b'\r\n'))),'bundle drift '+n);lf+=1
        print(f'PASS: {raw+lf}/274 bundle members ({raw} raw, {lf} newline-equivalent); {len(missing)} unavailable')
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','server','server_audit','sanitizer_version','memcheck_batch','racecheck_batch','initcheck_batch','synccheck_batch','memcheck_trained','memcheck_server','stress']
        need(s['status']=='pass' and s['bundle_manifest_sha256']==v.sha(z.read('COLAB_BUNDLE_MANIFEST.json')) and [c['name'] for c in s['commands']]==names and all(c['exit_code']==0 for c in s['commands']),'command status');need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment');cache=z.read('CMakeCache.txt').decode();need(all(t in cache for t in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build config');need('100% tests passed, 0 tests failed out of 24' in z.read('ctest.txt').decode() and re.search(r'Ran 111 tests.*\n\nOK',z.read('python.txt').decode()) and z.read('stress.txt').decode().count('Passed')==100,'regression/stress');print('PASS: T4 SM75 Release, 19 commands, 24 CTest, 111 Python, 100 stress repeats')
        r=json.loads(z.read('F09_T03_continuous_colab.json'));need(audit_partial(r)==pin['colab_summary'],'Colab summary');need(r['summary']['success']==180 and r['summary']['failed']==12 and r['summary']['tokens']==1096 and r['summary']['sampled']==44 and r['summary']['logit_comparisons']==313344,'Colab counts')
        if v.MERGES.is_file():v.audit(r,v.MERGES)
        else:need(a.allow_missing_local,'real merges required')
        for model in v.MODELS:
            cpu=r['diagnostics']['cpu-seq'][model];gpu=r['diagnostics']['cuda-batch'][model];need(all(x['reference']==y['reference'] and x['actual']==x['reference'] for x,y in zip(cpu['rows'],gpu['rows'])),'cross-backend diagnostic references')
        need(all(all(x[f]==y[f] for f in v.FIELDS) for x,y in zip(r['baseline']['cpu-seq'],r['baseline']['cuda-batch'])),'cross-backend generation');print('PASS: shared CPU reference exact, all diagnostic argmax and four baseline outputs agree')
        for name in names[12:18]:
            expected='========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if name=='racecheck_batch' else '========= ERROR SUMMARY: 0 errors';need(z.read(name+'.log').decode().splitlines()==['========= COMPUTE-SANITIZER',expected],'sanitizer '+name)
            trace=json.loads(z.read(name+'.txt'))
            if name=='memcheck_server':need(v.audit_probe(trace,r['baseline']['cuda-batch'],'cuda-batch',4,4,'continuous')==(9,56),'sanitized server')
            else:
                model='trained' if name=='memcheck_trained' else 'tiny_window8';need(trace==r['diagnostics']['cuda-batch'][model],'sanitized diagnostic differs');v.audit_diagnostic(trace,'cuda-batch',model)
        print('PASS: six sanitizer logs, 261120 repeated diagnostic comparisons exact to normal run, 9 server successes/56 IDs, zero errors')
    with zipfile.ZipFile(BASE/'F09_T03_ColabEvidence_failed.zip') as z:
        need(z.testzip() is None,'failed archive CRC');m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'));need(len(m['files'])==273 and 'artifacts/inference/f03_base_v1/tiny_window8/config.json' not in m['files'] and s['status']=='failed' and s['commands'][-1]['name']=='server' and s['commands'][-1]['exit_code']==1 and 'FileNotFoundError' in z.read('server.txt').decode(),'original packaging failure');print('PASS: original failed run preserved; corrected bundle contains all three frozen configs')
    local=read(BASE/'F09_T03_synthetic_linux.json');need(audit_synthetic(local)==pin['cpu_summary'],'synthetic summary');checks=read(BASE/'F09_T03_local_checks.json');need(checks['summary']==local['summary'] and checks['tsan']['exit_code']==checks['ubsan']['exit_code']==checks['stress']['exit_code']==0 and checks['stress']['runs']==100 and checks['logs']['stress'].count('Passed')==100 and checks['ctest']['passed']==14 and checks['python_tests']['passed']==111,'local logs');print('PASS: Linux synthetic report, TSAN/UBSan and 100 stress repeats')
    terminal=(BASE/'F09_T03_windows_terminal.txt').read_text(encoding='utf-8');need('100% tests passed, 0 tests failed out of 15' in terminal and re.search(r'Ran 111 tests.*\n\nOK',terminal) and terminal.count('server.continuous ................   Passed')==201 and '156672 diagnostic logit comparisons, max abs=0' in terminal,'Windows terminal');print('PASS: Windows terminal, 15 CTest, 111 Python, 200 stress repeats')
    win=BASE/'F09_T03_continuous_windows.json'
    if win.is_file():
        w=read(win);need(tuple(w['backends'])==('cpu-seq',) and w['platform'].startswith('Windows') and not w['missing'],'Windows identity');need(v.audit(w,v.MERGES)==pin['cpu_summary'],'Windows summary');need(all(all(x[f]==y[f] for f in v.FIELDS) for x,y in zip(w['baseline']['cpu-seq'],r['baseline']['cpu-seq'])),'Windows output mismatch');need(set(w['executable_sha256'])=={'data_generate.exe','data_batch_diagnostic.exe','data_continuous_probe.exe'},'Windows binaries');
        for n,h in w['executable_sha256'].items():need(v.file_sha(a.build_dir/n)==h,'Windows executable '+n)
        for probe in w['probes']:
            m=probe['metrics'];line=f"PASS: cpu-seq {probe['policy']} {probe['clients']} clients: {m['succeeded']} successes, {m['generated_tokens']} IDs, histogram={m['decode_histogram']}, refills={m['refills_while_active']}";need(line in terminal,'Windows histogram mismatch')
        print('PASS: Windows real BPE, sampling, histograms, all three executable hashes')
    else:need(a.allow_missing_local,'original Windows report required');print('PARTIAL: Windows original JSON and binaries not supplied locally')
    print('F09-T03 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))
if __name__=='__main__':main()
