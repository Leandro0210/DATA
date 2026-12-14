"""Audit F08-T02 evidence, without rerunning inference. Strict mode requires real BPE and Windows JSON."""
import argparse
import json
import math
import re
import zipfile
from pathlib import Path
from verify_generation import (ROOT, ARTIFACTS, MERGES, MERGES_SHA, SOURCES, CPU, GPU,
    inputs, PIN, sha, file_sha, require, probabilities, uniforms, select,
    read_merges, expansions, cases, audit)

BASE = ROOT / 'docs/evidence'

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def lf_sha(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))

def check_members(files, partial):
    raw_count = lf_count = 0
    missing = []
    for name, digest in files.items():
        p = ROOT / name
        require(ROOT in p.resolve().parents and not p.is_symlink(), 'unsafe member '+name)
        if not p.is_file():
            require(partial and (name.startswith('reference/upstream/') or name==MERGES.relative_to(ROOT).as_posix()), 'missing '+name)
            missing.append(name); continue
        raw = p.read_bytes()
        if sha(raw)==digest:
            raw_count+=1; continue
        require(not name.startswith(('artifacts/', 'reference/upstream/', 'models/')) and b'\x00' not in raw, 'binary drift '+name)
        lf=raw.replace(b'\r\n',b'\n')
        require(digest in (sha(lf), sha(lf.replace(b'\n',b'\r\n'))), 'member drift '+name)
        lf_count+=1
    print(f'PASS: {raw_count+lf_count}/{len(files)} bundle members ({raw_count} raw, {lf_count} newline-equivalent); {len(missing)} unavailable')
    return dict(raw=raw_count, newline_equivalent=lf_count, missing=missing)

def audit_report(report, backends, artifacts, sources, real_cases, merges, exp):
    require(report['schema_version']==1 and report['task']=='F08-T02' and report['synthetic_tokenizer'] is False, 'report identity')
    require(report['backends']==list(backends) and report['platform'].startswith('Linux' if backends==GPU else 'Windows'), 'backend/platform')
    require(report['artifact_sha256']==artifacts and report['source_sha256_lf']==sources and report['merges_sha256']==MERGES_SHA, 'report pins')
    require(re.fullmatch('[0-9a-f]{64}',report['executable_sha256']) is not None,'exe digest')
    g=load(ARTIFACTS/'trained/generation.json')
    if real_cases is None:
        # Partial check: raw prompt and IDs frozen in received report, not a BPE reconstruction.
        raw=g['prompt'].encode(); other='Fútbol\nBolivia 🇧🇴'.encode(); z=bytes(32)
        real_cases=[('football_greedy','trained',raw,50,(0.,0,1.),256,3164160),('unicode_greedy','trained',other,8,(0.,0,1.),256,3164160),('football_sampling','trained',raw,12,(.8,40,.9),256,3164160),('unicode_sampling','trained',other,8,(1.,0,.9),256,3164160),('zero','tiny_random',b'a',0,(0.,0,1.),32,17152),('full_context','tiny_random',z,4,(0.,0,1.),32,17152),('clipped','tiny_window8',z[:-1],5,(.8,40,.9),32,17152)]
    expected_counts=[50,8,12,8,0,1,2]
    expected_prompt_ids=[g['prompt_ids'],[70,962,10,66,867,256,240,159,135,167,240,159,135,180],g['prompt_ids'],[70,962,10,66,867,256,240,159,135,167,240,159,135,180],[97],[0]*32,[0]*31]
    rows=report['rows']; require(len(rows)==7*len(backends),'row count')
    comparisons=0; total=0; maxerr=0.; per_backend={b:0. for b in backends[1:]}
    by_case={}
    for i,case in enumerate(real_cases):
        name,model,raw,count,mode,context,cache=case; ref=None; n=expected_counts[i]
        for j,b in enumerate(backends):
            row=rows[i*len(backends)+j]; d=row['result']
            require(set(row)=={'case','model','mode','count','result'} and (row['case'],row['model'],row['mode'],row['count'])==(name,model,list(mode),count),'row metadata')
            require(set(d)=={'backend','prompt_hex','prompt_ids','generated_ids','continuation_hex','position','stop_reason','cache_bytes','workspace_bytes','logits'},'row schema')
            require(d['backend']==b and d['prompt_hex']==raw.hex() and d['prompt_ids']==expected_prompt_ids[i],'prompt')
            require(len(d['generated_ids'])==len(d['logits'])==n and d['position']==(len(d['prompt_ids'])+n-1 if n else 0),'position/count')
            require(d['stop_reason']==('context_limit' if n<count else 'max_new_tokens') and d['cache_bytes']==cache,'stop/cache')
            require(type(d['workspace_bytes']) is int and ((d['workspace_bytes']>0)==(b=='cuda-opt')) and d['workspace_bytes']>=0,'workspace')
            require(bytes.fromhex(d['continuation_hex']).hex()==d['continuation_hex'],'canonical bytes')
            if merges is not None:
                require(audit(d,case,b,merges,exp)==n,'BPE audit')
            for logits,t,u in zip(d['logits'],d['generated_ids'],uniforms(1337,n)):
                require(type(t) is int and 0<=t<1024 and len(logits)==1024 and all(math.isfinite(x) for x in logits),'logit/id range')
                dist=probabilities(logits,*mode)
                require(t==(dist[0][0] if mode[0]==0 else select(dist,u)),'sample mismatch')
            if i==0:
                require(all(d[k]==g[k] for k in ('prompt_ids','generated_ids','continuation_hex')),'frozen greedy mismatch')
            if ref is None: ref=d
            else:
                require(d['generated_ids']==ref['generated_ids'] and d['continuation_hex']==ref['continuation_hex'],'observed common prefix changed')
                for xs,ys in zip(d['logits'],ref['logits']):
                    for x,y in zip(xs,ys):
                        err=abs(x-y); require(err<=.001+.0001*abs(y),'logits tolerance')
                        maxerr=max(maxerr,err); per_backend[b]=max(per_backend[b],err); comparisons+=1
            total+=n
        by_case[name]=ref
    require((report['configurations'],report['generated_ids'],report['captured_logits'],report['compared_logits'],report['max_abs'],report['invalid_cli_rejected'])==(7*len(backends),total,total*1024,comparisons,maxerr,13 if backends==GPU else 14),'summary mismatch')
    require(total==81*len(backends) and comparisons==82944*(len(backends)-1),'counts')
    require(per_backend['cpu-mt']==0,'CPU mismatch')
    print(f'PASS: {len(rows)} configurations, {total} sampled IDs independently regenerated, {total*1024} finite captured logits, {comparisons} cross-backend comparisons; max abs={maxerr:.9g}')
    print('PASS: all generated IDs and continuation bytes agree across backends; frozen 50-ID greedy exact')
    return dict(max_abs=maxerr, per_backend=per_backend, configurations=len(rows), ids=total, captured=total*1024, comparisons=comparisons),by_case

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true',help='Audit Colab without real BPE/course files/Windows JSON; not sufficient to close PR')
    p.add_argument('--windows-report',type=Path,default=BASE/'F08_T02_generation_windows.json')
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    a=p.parse_args(); pin=load(BASE/'F08_T02_validation.json')
    evidence=BASE/'F08_T02_ColabEvidence.zip'; require(file_sha(evidence)==pin['evidence_sha256'],'evidence hash')
    require(lf_sha(BASE/'F08_T02_windows_terminal.txt')==pin['windows_terminal_sha256_lf'],'terminal hash')
    with zipfile.ZipFile(evidence) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==17,'zip integrity')
        require({n:sha(z.read(n)) for n in z.namelist()}==pin['evidence_members_sha256'],'evidence member hashes')
        m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json')); s=json.loads(z.read('run_status.json'))
        require(m['task']=='F08-T02' and m['git_head'].startswith('82874e8') and m['branch']=='feature/text-generation' and len(m['files'])==235,'bundle identity')
        require(m['files']==pin['bundle_members_sha256'] and s['bundle_manifest_sha256']==sha(z.read('COLAB_BUNDLE_MANIFEST.json')),'bundle pin')
        check_members(m['files'],a.partial)
        require(s['task']=='F08-T02' and s['status']=='pass' and len(s['commands'])==12 and all(c['exit_code']==0 for c in s['commands']),'runner status')
        require([c['name'] for c in s['commands']]==['gpu','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','verify','memcheck_cuda-naive','memcheck_cuda-opt'],'command schedule')
        require('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU metadata')
        cache=z.read('CMakeCache.txt').decode(); require(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build configuration')
        require('100% tests passed, 0 tests failed out of 22' in z.read('ctest.txt').decode() and 'Ran 97 tests' in z.read('python.txt').decode() and z.read('python.txt').decode().rstrip().endswith('OK'),'test status')
        print('PASS: T4 SM75 Release, 12 successful commands, 22 CTest, 97 Python')
        r=json.loads(z.read('F08_T02_generation_colab.json'))
        require(lf_sha(BASE/'F08_T02_generation_colab.json')==sha(z.read('F08_T02_generation_colab.json').replace(b'\r\n',b'\n')),'copied report')
        artifacts=inputs(ARTIFACTS); artifacts['trained/generation.json']=file_sha(ARTIFACTS/'trained/generation.json')
        require(artifacts['trained/generation.json']==load(PIN)['artifact_members_sha256']['trained/generation.json'],'frozen generation hash')
        sources={n:lf_sha(ROOT/n) for n in SOURCES}
        merges=exp=rc=None
        if MERGES.is_file():
            require(file_sha(MERGES)==MERGES_SHA,'real tokenizer hash');merges=read_merges(MERGES);exp=expansions(merges);rc=cases(ARTIFACTS,merges)
        else: require(a.partial,'real tokenizer required')
        stats,by_case=audit_report(r,GPU,artifacts,sources,rc,merges,exp)
        require(stats==pin['colab_recomputed'],'pinned metrics mismatch')
        for b in GPU[2:]:
            log=z.read('memcheck_'+b+'.txt').decode();require('ERROR SUMMARY: 0 errors' in log,'memcheck')
            d=json.loads(next(l for l in log.splitlines() if l.startswith('{')))
            ref=by_case['football_sampling']; require(d['backend']==b and d['prompt_ids']==ref['prompt_ids'] and d['prompt_hex']==ref['prompt_hex'] and d['generated_ids']==ref['generated_ids'][:4] and d['position']==11 and d['cache_bytes']==3164160 and d['stop_reason']=='max_new_tokens' and d['logits']==[],'memcheck trace')
            require(d['continuation_hex']==b', siendo la segunda '.hex(),'memcheck bytes')
            if exp is not None: require(b''.join(exp[i] for i in d['generated_ids']).hex()==d['continuation_hex'],'memcheck decoding')
        print('PASS: two trained Memcheck traces, 4 IDs each, 0 errors')
    if a.partial:
        print('PARTIAL: Windows JSON not audited; if tokenizer unavailable BPE encode/decode not recomputed. Run without --partial before commit.');return
    w=load(a.windows_report); ws,wcases=audit_report(w,CPU,artifacts,sources,rc,merges,exp)
    require(ws['max_abs']==0 and file_sha(a.build_dir/'data_generate.exe')==w['executable_sha256'],'Windows report/executable mismatch')
    for name,ref in by_case.items():
        require(wcases[name]['generated_ids']==ref['generated_ids'] and wcases[name]['continuation_hex']==ref['continuation_hex'],'Windows/Colab text mismatch')
    print('PASS: real BPE independently encoded/decoded; Windows executable hash, Windows and Colab outputs match')
    print('F08-T02 validation complete')

if __name__=='__main__':main()
