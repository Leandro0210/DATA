"""Validate full parallel FP32 inference against sequential C++ and frozen PyTorch."""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from verify_cpu_transformer import ROOT, ARTIFACTS, PIN, MODELS, ATOL, RTOL, inputs, run, compare, argmax, file_sha, sha, require
from verify_cpu_cache import SOURCES as CACHE_SOURCES, invoke
from verify_cpu_ops_mt import SOURCES as OPS_SOURCES

WORKERS = (1, 2, 4, 8, 16)
SOURCES = tuple(dict.fromkeys(CACHE_SOURCES + OPS_SOURCES + (
    'include/data/cpu_transformer_mt.hpp', 'src/inference/cpu_transformer_mt.cpp',
    'src/inference/cpu_transformer_mt_cli.cpp', 'tests/unit/test_cpu_transformer_mt.cpp',
    'scripts/verify_cpu_transformer_mt.py')))


def verify(artifacts, build):
    suffix = '.exe' if platform.system() == 'Windows' else ''
    exe, seq, cache = (build/(n+suffix) for n in ('data_cpu_transformer_mt_cli', 'data_cpu_transformer_cli', 'data_cpu_cache_cli'))
    hashes = inputs(artifacts)
    hashes['trained/generation.json'] = file_sha(artifacts/'trained/generation.json')
    require(hashes['trained/generation.json'] == json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']['trained/generation.json'], 'generation hash')
    vectors, greedy, full_cases, invalid = [], [], [], []
    def call(w, workers, mode, ids, count=None):
        args = [str(exe), str(w), str(workers), mode]
        if count is not None: args.append(str(count))
        return json.loads(subprocess.check_output(args+list(map(str,ids)), text=True))
    def metrics(y, ref, baseline, meta):
        a = compare(y,ref,ATOL,RTOL); b = compare(y,baseline,ATOL,RTOL)
        require(y['values']==baseline['values'], 'nonexact sequential output')
        require(argmax(y['values'])==argmax(ref['values']), 'argmax mismatch')
        vectors.append(dict(meta,pytorch=a,sequential=b,argmax=argmax(y['values'])))
    for name in MODELS:
        root = artifacts/name; w = root/'weights.bin'
        official = json.loads((root/'reference.json').read_text(encoding='utf-8'))
        inc = json.loads((root/'incremental_reference.json').read_text(encoding='utf-8'))
        cfg = inc['config']; ctx,vocab = cfg['context'],cfg['vocab_size']
        require(official['config']==cfg and (inc['atol'],inc['rtol'],inc['dtype'])==(ATOL,RTOL,'float32'),'reference config')
        bytes_expected = 4*cfg['n_layers']*cfg['d_model']*(2*ctx+cfg['conv_width']-1)
        for family, entries, key in [('official',official['entries'],'last_logits'),('incremental_prefill',inc['cases'],'prefill_logits')]:
            for i,entry in enumerate(entries):
                ids=entry['prompt']; ref={'shape':[1,vocab],'values':entry[key]}; baseline=run(seq,w,'prefill',ids,vocab)
                for workers in WORKERS:
                    out=call(w,workers,'prefill',ids)
                    metrics(out,ref,baseline,dict(model=name,workers=workers,family=family,case=i,position=len(ids)))
        ids=next(e['prompt'] for e in official['entries'] if len(e['prompt'])==ctx)
        baseline=run(seq,w,'forward',ids,vocab)
        for workers in WORKERS:
            out=call(w,workers,'forward',ids)
            m=compare(out,baseline,ATOL,RTOL);require(out==baseline,'full forward not exact')
            require(out==call(w,workers,'forward',ids),'forward nondeterministic')
            full_cases.append(dict(model=name,workers=workers,context=ctx,**m,repeat_exact=True))
        for i,case in enumerate(inc['cases']):
            prompt=case['prompt']; steps=case['decode'];ids=prompt+[s['input_token'] for s in steps]
            baseline=invoke(cache,w,'trace',len(prompt),ids)
            require(baseline['position']==len(ids) and baseline['cache_bytes']==bytes_expected,'seq cache state')
            for workers in WORKERS:
                out=call(w,workers,'trace',ids,len(prompt))
                require(out==baseline,'trace differs from seq')
                require(out==call(w,workers,'trace',ids,len(prompt)),'trace nondeterministic')
                require(out['shape']==[len(steps)+1,vocab] and len(out['values'])==(len(steps)+1)*vocab,'trace shape')
                for j,ref in enumerate([case['prefill_logits']]+[s['logits'] for s in steps]):
                    pos=len(prompt)+j
                    if j: require(steps[j-1]['cache_position']==pos,'ref pos')
                    sl=slice(j*vocab,(j+1)*vocab)
                    metrics({'shape':[1,vocab],'values':out['values'][sl]}, {'shape':[1,vocab],'values':ref}, {'shape':[1,vocab],'values':baseline['values'][sl]}, dict(model=name,workers=workers,family='decode' if j else 'cached_prefill',case=i,position=pos))
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(official['entries'])]
        if name=='trained':
            g=json.loads((root/'generation.json').read_text(encoding='utf-8'));entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ref in entries:
            baseline=invoke(cache,w,'greedy',50,prompt)
            require(baseline['generated_ids']==ref and len(ref)==min(50,ctx-len(prompt)+1),'seq greedy reference')
            for workers in WORKERS:
                out=call(w,workers,'greedy',prompt,50)
                require(out==baseline and out['position']==len(prompt)+len(ref)-1 and out['cache_bytes']==bytes_expected,'greedy mismatch')
                greedy.append(dict(model=name,workers=workers,family=family,case=i,prompt_length=len(prompt),generated_ids=out['generated_ids'],position=out['position'],cache_bytes=out['cache_bytes']))
        for args in [('0','prefill','0'),('257','prefill','0'),('2','prefill'),('2','prefill','-1'),('2','prefill',str(vocab)),('2','prefill',*(['0']*(ctx+1))),('2','trace','0','0'),('2','trace','2','0'),('2','greedy','1'),('2','wrong','1','0')]:
            result=subprocess.run([str(exe),str(w),*args],capture_output=True,text=True)
            require(result.returncode!=0 and not result.stdout.strip(),'invalid CLI accepted');invalid.append(dict(model=name,args=list(args)))
        print(f'PASS: {name}: all five worker counts, full forward, prefill, trace, greedy',flush=True)
    require(len(vectors)==390 and len(greedy)==80 and sum(len(g['generated_ids']) for g in greedy)==1855,'counts')
    require(len(full_cases)==15 and sum(c['values'] for c in full_cases)==1638400,'full count')
    return dict(schema_version=1,platform=platform.platform(),python=platform.python_version(),workers=list(WORKERS),atol=ATOL,rtol=RTOL,
                executable_sha256={p.name:file_sha(p) for p in (exe,seq,cache)},artifact_sha256=hashes,
                source_sha256_lf={n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},vectors=vectors,greedy=greedy,full_cases=full_cases,invalid=invalid,
                vectors_verified=len(vectors),values_verified=sum(v['pytorch']['values'] for v in vectors),full_values_verified=sum(c['values'] for c in full_cases),greedy_sequences=len(greedy),greedy_tokens=sum(len(g['generated_ids']) for g in greedy),max_abs_pytorch=max(v['pytorch']['max_abs'] for v in vectors),max_abs_sequential=max(v['sequential']['max_abs'] for v in vectors))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F05_T02_transformer_mt_windows.json');a=p.parse_args()
    require(not a.out.exists(),'report exists: use --out');r=verify(a.artifacts.resolve(),a.build_dir.resolve());a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {r["vectors_verified"]} vectors, {r["values_verified"]} logits, {r["full_values_verified"]} full logits, {r["greedy_sequences"]} greedy sequences, {r["greedy_tokens"]} tokens; max abs PyTorch={r["max_abs_pytorch"]:.9g}, seq={r["max_abs_sequential"]:.9g}; report: {a.out}')
if __name__=='__main__':main()
