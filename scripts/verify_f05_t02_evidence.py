"""Audit frozen F05-T02 evidence without regenerating reports. Default: original Windows run."""
import argparse
import json
import math
import platform
from pathlib import Path
from verify_cpu_transformer_mt import ROOT, ARTIFACTS, PIN, MODELS, WORKERS, SOURCES, ATOL, RTOL, inputs, argmax, file_sha, sha, require

E = ROOT/'docs/evidence'
DETAILS = ('vectors', 'greedy', 'full_cases', 'invalid')

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def lf_sha(p):
    return sha(p.read_bytes().replace(b'\r\n', b'\n'))

def summary(r):
    return {k:v for k,v in r.items() if k not in DETAILS}

def metrics(m, count, exact=False):
    require(set(m)=={'values','max_abs','rmse','max_tolerance_fraction'} and m['values']==count, 'metric schema/count')
    a,b,c = (m[k] for k in ('max_abs','rmse','max_tolerance_fraction'))
    require(all(math.isfinite(x) and x>=0 for x in (a,b,c)) and b<=a and c<=1, 'metric bounds')
    require(not exact or a==b==c==0, 'nonexact sequential comparison')
    require(a==0 or c>0, 'inconsistent tolerance metric')

def audit(r, expected, artifacts):
    require(summary(r)==expected, 'summary differs from frozen evidence')
    require(r['workers']==list(WORKERS) and (r['atol'],r['rtol'])==(ATOL,RTOL), 'policy')
    vectors=[]; greedy=[]; full=[]; invalid=[]
    for name in MODELS:
        root=artifacts/name
        off=read(root/'reference.json'); inc=read(root/'incremental_reference.json')
        cfg=inc['config']; ctx,vocab=cfg['context'],cfg['vocab_size']
        require(off['config']==cfg and (inc['atol'],inc['rtol'],inc['dtype'])==(ATOL,RTOL,'float32'), 'reference config')
        def vector(w,f,i,pos,ref):
            vectors.append((dict(model=name,workers=w,family=f,case=i,position=pos,argmax=argmax(ref)),ref))
        for family,entries,key in [('official',off['entries'],'last_logits'),('incremental_prefill',inc['cases'],'prefill_logits')]:
            for i,entry in enumerate(entries):
                for w in WORKERS: vector(w,family,i,len(entry['prompt']),entry[key])
        for w in WORKERS: full.append(dict(model=name,workers=w,context=ctx,values=ctx*vocab,max_abs=0.0,rmse=0.0,max_tolerance_fraction=0.0,repeat_exact=True))
        for i,c in enumerate(inc['cases']):
            for w in WORKERS:
                vector(w,'cached_prefill',i,len(c['prompt']),c['prefill_logits'])
                for j,s in enumerate(c['decode'],1):
                    require(s['cache_position']==len(c['prompt'])+j,'reference position')
                    vector(w,'decode',i,s['cache_position'],s['logits'])
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(off['entries'])]
        if name=='trained':
            g=read(root/'generation.json'); entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ref in entries:
            require(len(ref)==min(50,ctx-len(prompt)+1),'greedy length')
            for w in WORKERS:
                greedy.append(dict(model=name,workers=w,family=family,case=i,prompt_length=len(prompt),generated_ids=ref,position=len(prompt)+len(ref)-1,cache_bytes=4*cfg['n_layers']*cfg['d_model']*(2*ctx+cfg['conv_width']-1)))
        for args in [('0','prefill','0'),('257','prefill','0'),('2','prefill'),('2','prefill','-1'),('2','prefill',str(vocab)),('2','prefill',*(['0']*(ctx+1))),('2','trace','0','0'),('2','trace','2','0'),('2','greedy','1'),('2','wrong','1','0')]:
            invalid.append(dict(model=name,args=list(args)))
    require(len(r['vectors'])==len(vectors)==r['vectors_verified']==390,'vector count')
    by_case={}; values=0; max_fraction=0.0
    for row,(identity,ref) in zip(r['vectors'],vectors):
        require({k:v for k,v in row.items() if k not in ('pytorch','sequential')}==identity,'vector identity/argmax')
        m=row['pytorch']; metrics(m,len(ref)); metrics(row['sequential'],len(ref),True)
        # Bound the max error by the largest possible allowed error, and check the reported fraction bounds.
        lo=ATOL+RTOL*min(map(abs,ref)); hi=ATOL+RTOL*max(map(abs,ref))
        require(m['max_abs']<=hi and m['max_abs']/hi-1e-12<=m['max_tolerance_fraction']<=m['max_abs']/lo+1e-12,'reference tolerance bounds')
        key=(row['model'],row['family'],row['case'],row['position'])
        require(by_case.setdefault(key,m)==m,'worker metrics differ despite exact seq')
        values+=m['values']; max_fraction=max(max_fraction,m['max_tolerance_fraction'])
    require(values==r['values_verified']==399360,'logit count')
    require(max(v['pytorch']['max_abs'] for v in r['vectors'])==r['max_abs_pytorch'] and r['max_abs_sequential']==0,'maxima')
    require(r['full_cases']==full and len(full)==15 and sum(c['values'] for c in full)==r['full_values_verified']==1638400,'full forward cases')
    require(r['greedy']==greedy and len(greedy)==r['greedy_sequences']==80 and sum(len(g['generated_ids']) for g in greedy)==r['greedy_tokens']==1855,'greedy sequences')
    require(r['invalid']==invalid and len(invalid)==30,'invalid case coverage')
    print(f"PASS: {r['platform']}: 390 vectors, 399360 logits, 1638400 full logits, 80 greedy sequences, 1855 tokens; max abs PyTorch={r['max_abs_pytorch']:.9g}, seq exact, tolerance fraction={max_fraction:.9g}")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--linux-only',action='store_true'); p.add_argument('--artifacts',type=Path,default=ARTIFACTS); p.add_argument('--build-dir',type=Path,default=ROOT/'build'); a=p.parse_args()
    meta=read(E/'F05_T02_validation.json'); win=meta['windows_terminal_summary']; linux=meta['linux_summary']
    require(win['source_sha256_lf']==linux['source_sha256_lf'] and set(SOURCES)==set(win['source_sha256_lf']) and len(SOURCES)==34,'source identity')
    for n,h in win['source_sha256_lf'].items():
        require(lf_sha(ROOT/n)==h,f'source changed: {n}'); print(f'PASS: source {n}')
    for n,h in meta['linux_evidence_sha256_lf'].items(): require(lf_sha(E/n)==h,f'evidence hash: {n}')
    hashes=inputs(a.artifacts); hashes['trained/generation.json']=file_sha(a.artifacts/'trained/generation.json')
    require(hashes==win['artifact_sha256']==linux['artifact_sha256'] and hashes['trained/generation.json']==read(PIN)['artifact_members_sha256']['trained/generation.json'],'artifact hashes')
    print('PASS: 11 frozen artifact hashes')
    audit(read(E/'F05_T02_transformer_mt_linux.json'),linux,a.artifacts)
    tests=read(E/'F05_T02_tests_linux.json')['commands']
    for k in ('configure','build','ctest','python','verifier','strict'): require(tests[k]['exit']==0,k)
    require('0 tests failed out of 10' in tests['ctest']['output'] and 'Ran 41 tests' in tests['python']['output'],'test counts')
    for k in ('ubsan','tsan'):
        require(tests[k]['compile_exit']==tests[k]['run_exit']==0 and 'PASS: 45 worker/width/window combinations' in tests[k]['output'],k)
    print('PASS: frozen Linux strict/UBSan/TSAN evidence')
    g=read(a.artifacts/'trained/generation.json'); extra=meta['windows_terminal_prompt']
    require(extra['generated_ids']==g['generated_ids'] and extra['workers']==list(WORKERS) and extra['position']==len(g['prompt_ids'])+len(g['generated_ids'])-1,'captured prompt')
    print('PASS: captured Windows 50-token greedy prompt matches frozen reference')
    if not a.linux_only:
        require(platform.system()=='Windows','Windows audit requires Windows; use --linux-only for Linux evidence')
        audit(read(E/'F05_T02_transformer_mt_windows.json'),win,a.artifacts)
    expected=linux if a.linux_only else win
    for n,h in expected['executable_sha256'].items(): require(file_sha(a.build_dir/n)==h,f'original executable hash: {n}')
    print('PASS: original executable hashes')
    print('F05-T02 Linux evidence audit complete (Windows not checked)' if a.linux_only else 'F05-T02 validation complete')

if __name__=='__main__': main()
