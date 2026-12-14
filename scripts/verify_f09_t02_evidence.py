"""Audit F09-T02 archived server results; strict mode requires real BPE and Windows report/binaries."""
import argparse
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path
import verify_inference_server as v

ROOT=v.ROOT
BASE=ROOT/'docs/evidence'
PIN=BASE/'F09_T02_validation.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def need(ok,msg):
    v.require(ok,msg)

def audit_without_bpe(report):
    # Local reconstruction has no real merges. Recompute sampling and response
    # equality without claiming that BPE was independently encoded/decoded.
    need(report['task']=='F09-T02' and report['schema_version']==1 and report['synthetic_tokenizer'] is False and report['merges_sha256']==v.MERGES_SHA,'real report identity')
    need(report['source_sha256_lf']==v.source_pins() and report['artifact_sha256']==v.inputs(v.ARTIFACTS) and report['missing']==[],'report pins')
    backends=tuple(report['backends']);need(backends in (v.CPU,v.GPU) and set(report['isolated'])==set(backends),'backends')
    g=read(v.ARTIFACTS/'trained/generation.json');total=sampled=requests=0;seen=set()
    for backend in backends:
        rows=report['isolated'][backend];need(len(rows)==4,'isolated schedule')
        for row,(prompt,count,mode,seed) in zip(rows,v.CASES):
            ids=row['prompt_ids'];n=len(ids);need(row['backend']==backend and row['prompt_hex']==prompt.encode().hex() and 0<n<=256 and all(type(t) is int and 0<=t<1024 for t in ids),'prompt metadata')
            count=min(count,257-n);need(len(row['generated_ids'])==len(row['logits'])==count and row['position']==(n+count-1 if count else 0),'length')
            need(row['stop_reason']=='max_new_tokens','stop');bytes.fromhex(row['continuation_hex'])
            for logits,t,u in zip(row['logits'],row['generated_ids'],v.uniforms(seed,count)):
                need(len(logits)==1024 and all(math.isfinite(x) for x in logits),'finite logits')
                d=v.probabilities(logits,*mode);need(t==(d[0][0] if mode[0]==0 else v.select(d,u)),'sampling')
            sampled+=count
        need(rows[0]['prompt_ids']==g['prompt_ids'] and rows[0]['generated_ids']==g['generated_ids'][:6],'frozen greedy')
        for p in report['probes']:
            if p['backend']!=backend:continue
            key=(backend,p['clients']);need(key not in seen and key[1] in v.CLIENTS,'probe schedule');seen.add(key)
            total+=v.audit_probe(p,rows,*key);requests+=len(p['rows'])
    need(seen=={(b,c) for b in backends for c in v.CLIENTS} and len(report['probes'])==len(seen),'probes')
    need((requests,total,sampled,len(seen))==(report['successful_requests'],report['generated_ids'],report['isolated_sampled_ids'],report['failed_requests']),'counts')
    print(f'PASS: {requests} successful, {len(seen)} controlled failures, {total} matching generated IDs; {sampled} isolated sampling decisions recalculated (BPE partial)')
    return requests,total,sampled

def audit_synthetic(report, path):
    # The archived Linux report pins exact LF bytes. Git may check out this
    # synthetic TSV as CRLF on Windows. Only accept byte-identical content
    # after newline normalization; never relax the real tokenizer hash.
    raw = path.read_bytes()
    expected = report['merges_sha256']
    if v.sha(raw) == expected:
        return v.audit(report, path, True)
    canonical = raw.replace(b'\r\n', b'\n')
    need(v.sha(canonical) == expected, 'synthetic tokenizer hash mismatch (not just CRLF)')
    with tempfile.TemporaryDirectory(prefix='data_f09_t02_') as directory:
        copy = Path(directory) / 'merges.tsv'
        copy.write_bytes(canonical)
        result = v.audit(report, copy, True)
    print('PASS: synthetic Linux tokenizer CRLF normalized in temporary copy; exact archived hash verified')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=read(PIN)
    v.prior(a.allow_missing_local)
    for n,h in pin['evidence_sha256'].items():
        b=(BASE/n).read_bytes();need(h in (v.sha(b),v.sha(b.replace(b'\r\n',b'\n'))) if n.endswith(('.json','.txt')) else v.sha(b)==h,'evidence hash '+n)
    with zipfile.ZipFile(BASE/'F09_T02_ColabEvidence.zip') as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==21,'archive')
        manifest=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));status=json.loads(z.read('run_status.json'))
        need(manifest['task']=='F09-T02' and manifest['branch']=='feature/real-inference-server' and manifest['git_head'].startswith('a05bf9d'),'bundle identity')
        need(manifest['files']==pin['bundle_members_sha256'] and len(manifest['files'])==258,'manifest pins')
        raw=lf=0;missing=[]
        for n,h in manifest['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe path')
            if not f.is_file():
                need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:raw+=1;continue
            need(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\0' not in b,'binary drift '+n)
            t=b.replace(b'\r\n',b'\n');need(h in (v.sha(t),v.sha(t.replace(b'\n',b'\r\n'))),'bundle drift '+n);lf+=1
        print(f'PASS: {raw+lf}/258 bundle members ({raw} raw, {lf} newline-equivalent); {len(missing)} unavailable')
        need(status['status']=='pass' and status['bundle_manifest_sha256']==v.sha(z.read('COLAB_BUNDLE_MANIFEST.json')),'run status')
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','server','server_audit','sanitizer_version','memcheck_cuda-naive','memcheck_cuda-opt']
        need([c['name'] for c in status['commands']]==names and all(c['exit_code']==0 for c in status['commands']),'command status')
        need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment')
        cache=z.read('CMakeCache.txt').decode();need('CMAKE_BUILD_TYPE:STRING=Release' in cache and 'USE_CUDA:BOOL=ON' in cache and 'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75' in cache,'build config')
        need('100% tests passed, 0 tests failed out of 23' in z.read('ctest.txt').decode() and re.search(r'Ran 107 tests.*\n\nOK',z.read('python.txt').decode()),'regression')
        print('PASS: T4 SM75 Release, 14 successful commands, 23 CTest, 107 Python')
        report=json.loads(z.read('F09_T02_server_colab.json'));need(report==read(BASE/'F09_T02_server_colab.json') and tuple(report['backends'])==v.GPU,'Colab report')
        need(report['missing']==[],'Colab missing inputs');need(audit_without_bpe(report)==(180,760,64),'Colab counts')
        if v.MERGES.is_file():v.audit(report,v.MERGES)
        else:need(a.allow_missing_local,'real merges required')
        for b in v.GPU:
            need(all(all(r[f]==s[f] for f in v.FIELDS) for r,s in zip(report['isolated'][b],report['isolated']['cpu-seq'])),'cross-backend outputs')
        print('PASS: all four backends agree on IDs, bytes and context for all four isolated cases')
        for b in ('cuda-naive','cuda-opt'):
            need(z.read(f'memcheck_{b}.log').decode().splitlines()==['========= COMPUTE-SANITIZER','========= ERROR SUMMARY: 0 errors'],'Memcheck '+b)
            trace=json.loads(z.read(f'memcheck_{b}.txt'));need(v.audit_probe(trace,report['isolated'][b],b,4)==38,'Memcheck response count')
        print('PASS: two Memcheck traces, 18 successful requests, 2 expected failures, 76 generated IDs, 0 errors')
    with zipfile.ZipFile(BASE/'F09_T02_ColabEvidence_failed.zip') as z:
        need(z.testzip() is None,'failed archive CRC');m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'))
        need(len(m['files'])==257 and 'docs/evidence/F08_T03_validation.json' not in m['files'] and s['status']=='failed' and s['commands']==[],'original failed run')
    print('PASS: original packaging failure preserved; corrected bundle contains missing pin')
    local=read(BASE/'F09_T02_synthetic_linux.json');need(audit_synthetic(local,BASE/'F08_T02_synthetic_merges.tsv')==(90,380,32),'synthetic counts')
    terminal=(BASE/'F09_T02_windows_terminal.txt').read_text(encoding='utf-8')
    for s in ('100% tests passed, 0 tests failed out of 14','Ran 107 tests in 6.286s','90 successful server requests, 6 expected failures, 380 generated IDs matched isolated CLI; 32 isolated IDs independently verified'):
        need(s in terminal,'Windows terminal '+s)
    need(re.search(r'Ran 107 tests.*\n\nOK',terminal),'Windows Python')
    win=BASE/'F09_T02_server_windows.json'
    if win.is_file():
        r=read(win);need(tuple(r['backends'])==v.CPU and r['platform'].startswith('Windows') and r['missing']==[],'Windows report')
        need(v.audit(r,v.MERGES)==(90,380,32),'Windows counts')
        for b in v.CPU:
            need(all(all(x[f]==y[f] for f in v.FIELDS) for x,y in zip(r['isolated'][b],report['isolated'][b])),'Windows/Colab output mismatch')
        need(set(r['executable_sha256'])=={'data_generate.exe','data_inference_server_probe.exe'},'Windows binary names')
        for n,h in r['executable_sha256'].items():need(v.file_sha(a.build_dir/n)==h,'Windows executable '+n)
        print('PASS: Windows BPE, sampling, response IDs/bytes and both executable hashes verified')
    else:
        need(a.allow_missing_local,'original Windows report required');print('PARTIAL: Windows terminal only; JSON and binaries not supplied locally')
    print('F09-T02 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))

if __name__=='__main__':main()
