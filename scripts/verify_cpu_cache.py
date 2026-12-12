"""Validate cached CPU inference against frozen PyTorch and stateless CPU references."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from verify_cpu_transformer import (ROOT, ARTIFACTS, PIN, MODELS, ATOL, RTOL, SOURCES as BASE_SOURCES,
                                    inputs, run, argmax, compare, file_sha, sha, require)

SOURCES = BASE_SOURCES + ('include/data/cpu_cache.hpp', 'src/inference/cpu_cache.cpp',
                          'src/inference/cpu_cache_cli.cpp', 'tests/unit/test_cpu_cache.cpp',
                          'scripts/verify_cpu_cache.py')


def invoke(exe, weights, mode, count, ids):
    p = subprocess.run([str(exe), str(weights), mode, str(count), *map(str, ids)],
                       capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def verify(artifacts, build):
    suffix = '.exe' if platform.system() == 'Windows' else ''
    exe = build / ('data_cpu_cache_cli' + suffix)
    stateless = build / ('data_cpu_transformer_cli' + suffix)
    hashes = inputs(artifacts)
    pins = json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    name = 'trained/generation.json'
    hashes[name] = file_sha(artifacts/name)
    require(hashes[name] == pins[name], 'generation hash mismatch')
    vectors, greedy, models = [], [], []
    for name in MODELS:
        root = artifacts/name
        w = root/'weights.bin'
        official = json.loads((root/'reference.json').read_text(encoding='utf-8'))
        inc = json.loads((root/'incremental_reference.json').read_text(encoding='utf-8'))
        cfg = inc['config']; ctx, vocab = cfg['context'], cfg['vocab_size']
        require(official['config'] == cfg and (inc['atol'],inc['rtol'],inc['dtype']) == (ATOL,RTOL,'float32'), 'reference config')
        expected = 4*cfg['n_layers']*cfg['d_model']*(2*ctx+cfg['conv_width']-1)
        require(len(inc['cases']) == (6 if name=='trained' else 4) and len(official['entries'])==5,'case counts')
        for i,case in enumerate(inc['cases']):
            prompt=case['prompt']; steps=case['decode']; ids=prompt+[s['input_token'] for s in steps]
            out=invoke(exe,w,'trace',len(prompt),ids)
            require(out['position']==len(ids) and out['cache_bytes']==expected, 'trace state')
            require(out['shape']==[len(steps)+1,vocab] and len(out['values'])==(len(steps)+1)*vocab,'trace shape')
            require(all(math.isfinite(x) for x in out['values']), 'trace finitude')
            full=run(stateless,w,'forward',ids,vocab)
            for j,ref in enumerate([case['prefill_logits']]+[s['logits'] for s in steps]):
                pos=len(prompt)+j
                if j: require(steps[j-1]['cache_position']==pos,'reference position')
                y={'shape':[1,vocab],'values':out['values'][j*vocab:(j+1)*vocab]}
                py=compare(y,{'shape':[1,vocab],'values':ref},ATOL,RTOL)
                cpu=compare(y,{'shape':[1,vocab],'values':full['values'][(pos-1)*vocab:pos*vocab]},ATOL,RTOL)
                a,b=argmax(y['values']),argmax(ref)
                require(a==b,'argmax mismatch')
                vectors.append({'model':name,'case':i,'phase':'decode' if j else 'prefill','position':pos,
                                'argmax':a,'reference_argmax':b,'pytorch':py,'stateless':cpu})
            require(out==invoke(exe,w,'trace',len(prompt),ids),'trace repeat mismatch')
            print(f'PASS: {name} trace {i}, prompt={len(prompt)}, decode={len(steps)}, position={len(ids)}')
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(official['entries'])]
        if name=='trained':
            g=json.loads((root/'generation.json').read_text(encoding='utf-8'))
            entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ref in entries:
            out=invoke(exe,w,'greedy',50,prompt)
            require(len(ref)==min(50,ctx-len(prompt)+1),'reference greedy count')
            require(out['generated_ids']==ref,'greedy mismatch '+name+' '+family+' '+str(i))
            require(out['position']==len(prompt)+len(ref)-1 and out['cache_bytes']==expected,'greedy state')
            greedy.append({'model':name,'family':family,'case':i,'prompt_length':len(prompt),'generated_ids':out['generated_ids'],
                           'position':out['position'],'exact':True})
            print(f'PASS: {name} {family}[{i}] greedy {len(ref)} tokens exact')
        invalid=[('trace',0,[0]),('trace',2,[0]),('trace',1,[0]*(ctx+1)),('trace',1,[-1]),('trace',1,[vocab]),('greedy',1,[])]
        for mode,count,ids in invalid:
            p=subprocess.run([str(exe),str(w),mode,str(count),*map(str,ids)],capture_output=True,text=True)
            require(p.returncode!=0 and not p.stdout.strip(),'invalid CLI input accepted')
        models.append({'model':name,'cache_bytes':expected,'kv_bytes':4*cfg['n_layers']*cfg['d_model']*2*ctx,
                       'conv_bytes':4*cfg['n_layers']*cfg['d_model']*(cfg['conv_width']-1),'invalid_cli_rejected':len(invalid)})
    require(sum(v['phase']=='decode' for v in vectors)==35 and len(vectors)==49,'total reference count')
    return {'schema_version':1,'platform':platform.platform(),'python':platform.python_version(),
            'executable_sha256':file_sha(exe),'stateless_executable_sha256':file_sha(stateless),
            'artifact_sha256':hashes,'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
            'atol':ATOL,'rtol':RTOL,'vectors':vectors,'greedy':greedy,'models':models,
            'prefill_vectors':14,'decode_vectors':35,'values_verified':sum(v['pytorch']['values'] for v in vectors),
            'greedy_sequences':len(greedy),'greedy_tokens':sum(len(g['generated_ids']) for g in greedy),
            'max_abs_pytorch':max(v['pytorch']['max_abs'] for v in vectors),
            'max_abs_stateless':max(v['stateless']['max_abs'] for v in vectors),
            'max_tolerance_fraction':max(v['pytorch']['max_tolerance_fraction'] for v in vectors)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F04_T04_cache_windows.json')
    a=p.parse_args();require(not a.out.exists(),'report already exists: use --out')
    r=verify(a.artifacts.resolve(),a.build_dir.resolve())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {r["prefill_vectors"]} prefill + {r["decode_vectors"]} decode vectors, {r["values_verified"]} logits; {r["greedy_sequences"]} greedy sequences, {r["greedy_tokens"]} tokens; max abs={r["max_abs_pytorch"]:.9g}; report: {a.out}')

if __name__=='__main__':main()
