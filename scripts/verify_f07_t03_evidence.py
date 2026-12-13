"""Audit archived T4 evidence and frozen inputs without CUDA or rerunning GPU kernels."""
import argparse
import json
import math
import re
import zipfile
from pathlib import Path
from verify_cuda_transformer_opt import ROOT, ARTIFACTS, SOURCES, MODELS, ATOL, RTOL, frozen, metrics, require, sha, file_sha, argmax
from verify_cpu_ops import compare
from import_references import blob_id

EVIDENCE = ROOT / 'docs/evidence'
PIN = EVIDENCE / 'F07_T03_validation.json'
ARCHIVE = EVIDENCE / 'F07_T03_ColabEvidence.zip'
REPORT = EVIDENCE / 'F07_T03_cuda_transformer_opt_colab.json'
COMMANDS = ('gpu','nvidia_smi','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','verify','memcheck','racecheck','initcheck','synccheck','memcheck_trained')

def audit(allow_missing_course=False):
    pin=json.loads(PIN.read_text(encoding='utf-8'))
    require(file_sha(ARCHIVE)==pin['evidence_zip_sha256'],'evidence archive digest')
    with zipfile.ZipFile(ARCHIVE) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'archive CRC/duplicates')
        require(set(z.namelist())==set(pin['evidence_members_sha256']),'archive member set')
        raw={n:z.read(n) for n in z.namelist()}
    for n,b in raw.items():require(sha(b)==pin['evidence_members_sha256'][n],f'evidence member {n}')
    manifest=json.loads(raw['COLAB_BUNDLE_MANIFEST.json']); status=json.loads(raw['run_status.json']); report=json.loads(raw['F07_T03_cuda_transformer_opt_colab.json'])
    require(sha(raw['COLAB_BUNDLE_MANIFEST.json'])==status['bundle_manifest_sha256'],'bundle manifest digest')
    require(json.loads(REPORT.read_text(encoding='utf-8'))==report,'report copy')
    require(manifest['task']==status['task']=='F07-T03' and manifest['git_head']==pin['base_commit'] and manifest['branch']=='feature/cuda-transformer-optimized','base identity')
    require(len(manifest['files'])==204 and manifest['files']==pin['bundle_members_sha256'],'bundle member manifest')
    course=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))['files']
    missing=[]; exact=0; newline=0
    for n,h in manifest['files'].items():
        f=ROOT/n
        require(ROOT in f.resolve().parents,'bundle path')
        if n.startswith('reference/upstream/'):
            name=n.removeprefix('reference/upstream/');require(name in course,'course member')
            if not f.exists() and allow_missing_course:missing.append(n);continue
            b=f.read_bytes();require(blob_id(b)==course[name] and sha(b)==h,f'course {n}');exact+=1;continue
        b=f.read_bytes()
        if sha(b)==h:exact+=1;continue
        require(not n.startswith('artifacts/') and b'\x00' not in b,f'binary digest {n}')
        lf=b.replace(b'\r\n',b'\n')
        require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),f'bundle digest {n}');newline+=1
    print(f'PASS: {exact+newline}/204 bundle members ({exact} raw, {newline} newline-equivalent); {len(missing)} course files missing')
    require(not missing or allow_missing_course,'missing course files')
    artifact_hashes=frozen(ARTIFACTS)
    require(set(report['source_sha256_lf'])==set(SOURCES) and report['source_sha256_lf']==pin['source_sha256_lf'],'source set/digests')
    for n,h in report['source_sha256_lf'].items():require(sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n'))==h,f'source {n}')
    require(report['artifact_sha256']==artifact_hashes==pin['artifact_sha256'],'frozen inputs')
    require(report['atol']==ATOL==.001 and report['rtol']==RTOL==.0001,'tolerance')
    require(status['status']=='pass' and tuple(c['name'] for c in status['commands'])==COMMANDS and all(c['exit_code']==0 for c in status['commands']),'runner status')
    require(status['platform']==report['platform'] and status['python']==report['python'],'runtime metadata')
    require(raw['gpu.txt'].decode().strip()==pin['gpu'],'GPU identity')
    cmds={c['name']:c['argv'] for c in status['commands']}
    require(all(x in cmds['configure'] for x in ('-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_BUILD_TYPE=Release')),'CUDA build flags')
    require('100% tests passed, 0 tests failed out of 20' in raw['ctest.txt'].decode() and 'inference.cuda_transformer_opt' in raw['ctest.txt'].decode(),'CTest')
    require(re.search(r'Ran 80 tests in .*?\n\nOK\s*$',raw['python.txt'].decode()) is not None,'Python tests')
    for tool in ('memcheck','racecheck','initcheck','synccheck'):
        require(cmds[tool][:5]==['compute-sanitizer','--tool',tool,'--error-exitcode','91'] and cmds[tool][-1].endswith('/test_cuda_transformer_opt'),f'{tool} command')
        log=raw[tool+'.txt'].decode();require('PASS: 9 width/window combinations, independent states, all splits, invalid input, reset, context, greedy, workspace reuse' in log,f'{tool} test')
        summary='RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors'
        require(summary in log,f'{tool} summary')
    require(cmds['memcheck_trained'][:5]==['compute-sanitizer','--tool','memcheck','--error-exitcode','91'] and cmds['memcheck_trained'][5].endswith('/data_cuda_transformer_opt_cli') and cmds['memcheck_trained'][6].endswith('/trained/weights.bin'),'real memcheck command')
    require('V13.0.88' in raw['nvcc.txt'].decode() and '13.3.0' in raw['gcc.txt'].decode() and '2025.3.1.0' in raw['sanitizer_version.txt'].decode(),'toolchain metadata')
    require(report['executable_sha256']==pin['executable_sha256'] and set(report['executable_sha256'])=={'data_cuda_transformer_opt_cli','data_cuda_transformer_cli','data_cpu_transformer_cli','data_cpu_cache_cli'},'recorded executable digests')
    print('PASS: T4 SM75 Release, 16 successful commands, 20 CTest, 80 Python, synthetic sanitizers')
    captures=json.loads(raw['F07_T03_raw_logits.json'])
    require(report['schema_version']==captures['schema_version']==1,'schema')
    expected_vectors=[];expected_greedy=[];expected_invalid=[];expected_full=[]
    for name in MODELS:
        root=ARTIFACTS/name
        official=json.loads((root/'reference.json').read_text(encoding='utf-8'))
        inc=json.loads((root/'incremental_reference.json').read_text(encoding='utf-8'))
        cfg=inc['config'];ctx,vocab=cfg['context'],cfg['vocab_size']
        require(official['config']==cfg and (inc['atol'],inc['rtol'],inc['dtype'])==(ATOL,RTOL,'float32'),'reference config')
        cache_bytes=4*cfg['n_layers']*cfg['d_model']*(2*ctx+cfg['conv_width']-1)
        def add(family,i,pos,ref):
            expected_vectors.append((dict(model=name,family=family,case=i,position=pos),dict(shape=[1,vocab],values=ref)))
        for family,entries,key in [('official',official['entries'],'last_logits'),('incremental_prefill',inc['cases'],'prefill_logits')]:
            for i,e in enumerate(entries):add(family,i,len(e['prompt']),e[key])
        full_idx=next(i for i,e in enumerate(official['entries']) if len(e['prompt'])==ctx)
        expected_full.append((name,ctx,vocab,full_idx))
        for i,c in enumerate(inc['cases']):
            pos=len(c['prompt']);add('cached_prefill',i,pos,c['prefill_logits'])
            for j,s in enumerate(c['decode'],1):
                require(s['cache_position']==pos+j,'frozen position');add('decode',i,pos+j,s['logits'])
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(official['entries'])]
        if name=='trained':
            g=json.loads((root/'generation.json').read_text(encoding='utf-8'));entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ids in entries:
            require(len(ids)==min(50,ctx-len(prompt)+1),'frozen greedy length')
            expected_greedy.append(dict(model=name,family=family,case=i,prompt_length=len(prompt),generated_ids=ids,position=len(prompt)+len(ids)-1,cache_bytes=cache_bytes))
        for args in [('prefill',),('prefill','-1'),('prefill',str(vocab)),('prefill',*(['0']*(ctx+1))),('trace','0','0'),('trace','2','0'),('greedy','1'),('wrong','1','0')]:
            expected_invalid.append(dict(model=name,args=list(args)))
    require(len(captures['vectors'])==len(report['vectors'])==len(expected_vectors)==78,'vector count')
    require(report['greedy']==expected_greedy and len(expected_greedy)==16 and sum(len(v['generated_ids']) for v in expected_greedy)==371,'greedy IDs/state')
    require(report['invalid']==expected_invalid and len(expected_invalid)==24,'invalid CLI cases')
    maxima={'pytorch':0.,'sequential':0.,'naive':0.,'full':0.,'full_naive':0.,'last_row':0.};fractions=dict(maxima);count=0;full_count=0
    actual_by_key={}
    for c,v,(meta,ref) in zip(captures['vectors'],report['vectors'],expected_vectors):
        require(set(c)==set(meta)|{'gpu','cpu','naive'} and all(c[k]==val for k,val in meta.items()),'raw vector identity')
        m=metrics(c['gpu'],ref,c['cpu'],c['naive']);require(v==dict(meta,**m),'vector metrics mismatch')
        count+=m['pytorch']['values'];actual_by_key[(meta['model'],meta['family'],meta['case'],meta['position'])]=c
        for k in ('pytorch','sequential','naive'):
            maxima[k]=max(maxima[k],m[k]['max_abs']);fractions[k]=max(fractions[k],m[k]['max_tolerance_fraction'])
    require(len(captures['full_cases'])==len(report['full_cases'])==len(expected_full)==3,'full matrix count')
    for c,v,(name,ctx,vocab,index) in zip(captures['full_cases'],report['full_cases'],expected_full):
        require(c['model']==name and c['context']==ctx and c['gpu']['shape']==[ctx,vocab] and c['cpu']['shape']==[ctx,vocab],'full identity/shape')
        require(c['naive']['shape']==[ctx,vocab],'naive full shape')
        m=compare(c['gpu'],c['cpu'],ATOL,RTOL);nm=compare(c['gpu'],c['naive'],ATOL,RTOL)
        last=actual_by_key[(name,'official',index,ctx)]
        require(c['prefill']==last['gpu'],'captured prefill repeat')
        last_row={'shape':[1,vocab],'values':c['gpu']['values'][-vocab:]}
        consistency=compare(last_row,c['prefill'],ATOL,RTOL)
        require(argmax(last_row['values'])==argmax(c['prefill']['values']),'full/prefill argmax')
        require(v==dict(model=name,context=ctx,**m,naive=nm,last_row_consistency=consistency,repeat_exact=True),'full metrics mismatch')
        require(all(c[k]['values'][-vocab:]==last[k]['values'] for k in ('cpu','naive')),'baseline full/prefill last row')
        full_count+=m['values']
        for k,metric in (('full',m),('full_naive',nm),('last_row',consistency)):
            maxima[k]=max(maxima[k],metric['max_abs']);fractions[k]=max(fractions[k],metric['max_tolerance_fraction'])
    require(count==report['values_verified']==79872 and full_count==report['full_values_verified']==327680,'logit totals')
    require(report['vectors_verified']==78 and report['greedy_sequences']==16 and report['greedy_tokens']==371,'summary counts')
    require(maxima==pin['max_abs'] and fractions==pin['max_tolerance_fraction'],'max metric pins')
    for k in ('pytorch','sequential','naive','full','full_naive'):
        require(maxima[k]==report['max_abs_'+k],'summary maximum '+k)
    print(f'PASS: 78 vectors, {count} logits per reference, {full_count} full logits per CPU/naive, 3072 last-row values; {3*count+2*full_count+3072} scalar comparisons recomputed exactly')
    print(f'PASS: 16 greedy sequences, 371 frozen IDs, 24 invalid CLI cases; maxima {maxima}')
    log=raw['memcheck_trained.txt'].decode().splitlines();require(log[-1]=='========= ERROR SUMMARY: 0 errors','real memcheck summary')
    actual=json.loads(next(line for line in log if line.startswith('{')))
    g=json.loads((ARTIFACTS/'trained/generation.json').read_text(encoding='utf-8'))
    require(cmds['memcheck_trained'][7:]==['trace','8',*map(str,g['prompt_ids']+g['generated_ids'][:4])],'real trace identity')
    require(actual['shape']==[5,1024] and len(actual['values'])==5120 and actual['position']==12 and actual['cache_bytes']==3164160 and all(math.isfinite(x) for x in actual['values']),'real trace state')
    require([argmax(actual['values'][i*1024:(i+1)*1024]) for i in range(5)]==g['generated_ids'][:5],'real trace greedy argmax')
    print('PASS: trained memcheck 5120 finite logits, five frozen greedy argmax IDs, cache state and 0 errors')
    if missing:print('LIMITATION: local audit lacks course bytes; strict audit required on original computer')
    print('F07-T03 validation complete' if not missing else 'F07-T03 local audit complete (course bytes pending)')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-course',action='store_true',help='local reconstruction only; never use for merge gate');a=p.parse_args();audit(a.allow_missing_course)
