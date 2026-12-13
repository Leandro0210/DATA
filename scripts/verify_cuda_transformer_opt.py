"""Validate full CUDA forward and cached decode against CPU, naive CUDA and frozen PyTorch; capture raw logits."""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from verify_cpu_transformer import ROOT, ARTIFACTS, PIN, MODELS, ATOL, RTOL, inputs, run, compare, argmax, file_sha, sha, require
from verify_cpu_cache import SOURCES as CACHE_SOURCES, invoke
from verify_cuda_transformer import SOURCES as NAIVE_SOURCES

SOURCES = tuple(dict.fromkeys(NAIVE_SOURCES + ('include/data/cuda_linear_opt.hpp','src/inference/cuda_linear_opt.cu',
    'include/data/cuda_norm_attention_opt.hpp','src/inference/cuda_norm_attention_opt.cu','include/data/cuda_transformer_opt.hpp',
    'src/inference/cuda_transformer_opt.cu','src/inference/cuda_transformer_opt_cli.cpp','tests/cuda/test_cuda_transformer_opt.cpp',
    'scripts/verify_cuda_transformer_opt.py')))

def frozen(artifacts):
    hashes=inputs(artifacts)
    hashes['trained/generation.json']=file_sha(artifacts/'trained/generation.json')
    require(hashes['trained/generation.json']==json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']['trained/generation.json'],'generation hash')
    return hashes

def metrics(y,ref,baseline,naive):
    a=compare(y,ref,ATOL,RTOL);b=compare(y,baseline,ATOL,RTOL)
    c=compare(y,naive,ATOL,RTOL)
    idx=argmax(y['values']);require(idx==argmax(ref['values'])==argmax(baseline['values'])==argmax(naive['values']),'argmax mismatch')
    return dict(pytorch=a,sequential=b,naive=c,argmax=idx)

def verify(artifacts,build):
    suffix='.exe' if platform.system()=='Windows' else ''
    exe,seq,cache,naive=(build/(n+suffix) for n in ('data_cuda_transformer_opt_cli','data_cpu_transformer_cli','data_cpu_cache_cli','data_cuda_transformer_cli'))
    hashes=frozen(artifacts)
    vectors,greedy,full_cases,invalid=[],[],[],[]
    raw={'schema_version':1,'vectors':[],'full_cases':[]}
    def record(y,ref,baseline,gold,meta):
        vectors.append(dict(meta,**metrics(y,ref,baseline,gold)))
        raw['vectors'].append(dict(meta,gpu=y,cpu=baseline,naive=gold))
    for name in MODELS:
        root=artifacts/name;w=root/'weights.bin'
        official=json.loads((root/'reference.json').read_text(encoding='utf-8'))
        inc=json.loads((root/'incremental_reference.json').read_text(encoding='utf-8'))
        cfg=inc['config'];ctx,vocab=cfg['context'],cfg['vocab_size']
        require(official['config']==cfg and (inc['atol'],inc['rtol'],inc['dtype'])==(ATOL,RTOL,'float32'),'reference config')
        expected_bytes=4*cfg['n_layers']*cfg['d_model']*(2*ctx+cfg['conv_width']-1)
        for family,entries,key in [('official',official['entries'],'last_logits'),('incremental_prefill',inc['cases'],'prefill_logits')]:
            for i,e in enumerate(entries):
                ids=e['prompt'];ref={'shape':[1,vocab],'values':e[key]};baseline=run(seq,w,'prefill',ids,vocab)
                y=run(exe,w,'prefill',ids,vocab)
                record(y,ref,baseline,run(naive,w,'prefill',ids,vocab),dict(model=name,family=family,case=i,position=len(ids)))
        ids=next(e['prompt'] for e in official['entries'] if len(e['prompt'])==ctx)
        baseline=run(seq,w,'forward',ids,vocab);y=run(exe,w,'forward',ids,vocab)
        m=compare(y,baseline,ATOL,RTOL);gold=run(naive,w,'forward',ids,vocab);nm=compare(y,gold,ATOL,RTOL)
        require(y==run(exe,w,'forward',ids,vocab),'forward nondeterministic')
        # GEMM versus GEMV changes accumulation order at the final projection.
        last={'shape':[1,vocab],'values':y['values'][-vocab:]}
        last_prefill=run(exe,w,'prefill',ids,vocab);consistency=compare(last,last_prefill,ATOL,RTOL)
        require(argmax(last['values'])==argmax(last_prefill['values']),'full/prefill final argmax mismatch')
        full_cases.append(dict(model=name,context=ctx,**m,naive=nm,last_row_consistency=consistency,repeat_exact=True))
        raw['full_cases'].append(dict(model=name,context=ctx,gpu=y,cpu=baseline,naive=gold,prefill=last_prefill))
        for i,case in enumerate(inc['cases']):
            prompt=case['prompt'];steps=case['decode'];ids=prompt+[s['input_token'] for s in steps]
            baseline=invoke(cache,w,'trace',len(prompt),ids);y=invoke(exe,w,'trace',len(prompt),ids)
            gold=invoke(naive,w,'trace',len(prompt),ids)
            for out in (baseline,y,gold):
                require(out['position']==len(ids) and out['cache_bytes']==expected_bytes and out['shape']==[len(steps)+1,vocab] and len(out['values'])==(len(steps)+1)*vocab,'trace state/shape')
            require(y==invoke(exe,w,'trace',len(prompt),ids),'trace nondeterministic')
            for j,ref in enumerate([case['prefill_logits']]+[s['logits'] for s in steps]):
                pos=len(prompt)+j;sl=slice(j*vocab,(j+1)*vocab)
                if j:require(steps[j-1]['cache_position']==pos,'reference position')
                record({'shape':[1,vocab],'values':y['values'][sl]},{'shape':[1,vocab],'values':ref},{'shape':[1,vocab],'values':baseline['values'][sl]},{'shape':[1,vocab],'values':gold['values'][sl]},dict(model=name,family='decode' if j else 'cached_prefill',case=i,position=pos))
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(official['entries'])]
        if name=='trained':
            g=json.loads((root/'generation.json').read_text(encoding='utf-8'));entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ref in entries:
            baseline=invoke(cache,w,'greedy',50,prompt);y=invoke(exe,w,'greedy',50,prompt)
            require(y==baseline==invoke(naive,w,'greedy',50,prompt) and y['generated_ids']==ref and len(ref)==min(50,ctx-len(prompt)+1),'greedy mismatch')
            require(y['position']==len(prompt)+len(ref)-1 and y['cache_bytes']==expected_bytes,'greedy state')
            greedy.append(dict(model=name,family=family,case=i,prompt_length=len(prompt),**y))
        for args in [('prefill',),('prefill','-1'),('prefill',str(vocab)),('prefill',*(['0']*(ctx+1))),('trace','0','0'),('trace','2','0'),('greedy','1'),('wrong','1','0')]:
            result=subprocess.run([str(exe),str(w),*args],capture_output=True,text=True)
            require(result.returncode!=0 and not result.stdout.strip(),'invalid CLI accepted');invalid.append(dict(model=name,args=list(args)))
        print(f'PASS: {name}: full forward, prefill, cache trace, greedy',flush=True)
    require(len(vectors)==78 and len(greedy)==16 and sum(len(g['generated_ids']) for g in greedy)==371,'reference counts')
    require(len(full_cases)==3 and sum(c['values'] for c in full_cases)==327680,'full count')
    report=dict(schema_version=1,platform=platform.platform(),python=platform.python_version(),atol=ATOL,rtol=RTOL,
        executable_sha256={p.name:file_sha(p) for p in (exe,seq,cache,naive)},artifact_sha256=hashes,
        source_sha256_lf={n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},vectors=vectors,greedy=greedy,full_cases=full_cases,invalid=invalid,
        vectors_verified=len(vectors),values_verified=sum(v['pytorch']['values'] for v in vectors),full_values_verified=sum(c['values'] for c in full_cases),greedy_sequences=len(greedy),greedy_tokens=sum(len(g['generated_ids']) for g in greedy),max_abs_pytorch=max(v['pytorch']['max_abs'] for v in vectors),max_abs_sequential=max(v['sequential']['max_abs'] for v in vectors),max_abs_full=max(c['max_abs'] for c in full_cases),max_abs_naive=max(v['naive']['max_abs'] for v in vectors),max_abs_full_naive=max(c['naive']['max_abs'] for c in full_cases))
    return report,raw

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build-cuda');p.add_argument('--out',type=Path,required=True);p.add_argument('--raw-out',type=Path,required=True);a=p.parse_args()
    require(a.out.resolve()!=a.raw_out.resolve() and not a.out.exists() and not a.raw_out.exists(),'output exists or collides')
    report,raw=verify(a.artifacts.resolve(),a.build_dir.resolve())
    for path,value in ((a.out,report),(a.raw_out,raw)):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,indent=2 if path==a.out else None,allow_nan=False);f.write('\n')
    print(f'PASS: {report["vectors_verified"]} vectors, {report["values_verified"]} logits, {report["full_values_verified"]} full logits, {report["greedy_sequences"]} greedy sequences, {report["greedy_tokens"]} tokens; PyTorch={report["max_abs_pytorch"]:.9g}, CPU={report["max_abs_sequential"]:.9g}')
if __name__=='__main__':main()
