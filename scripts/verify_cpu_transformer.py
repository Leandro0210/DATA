"""Compare stateless C++ forward/prefill with frozen F03 logits (stdlib only)."""
import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require, sha
from verify_cpu_ops import compare

MODELS = ('trained', 'tiny_random', 'tiny_window8')
ATOL, RTOL = 1e-3, 1e-4
SOURCES = ('CMakeLists.txt', 'include/data/config.hpp', 'src/core/config.cpp',
           'include/data/weights.hpp', 'src/inference/weights.cpp',
           'include/data/cpu_ops.hpp', 'src/inference/cpu_ops.cpp',
           'include/data/cpu_transformer.hpp', 'src/inference/cpu_transformer.cpp',
           'src/inference/cpu_transformer_cli.cpp', 'tests/unit/test_cpu_transformer.cpp',
           'scripts/verify_cpu_transformer.py', 'scripts/verify_cpu_ops.py',
           'scripts/verify_tllm_loader.py')


def inputs(artifacts):
    pins = json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    names = ['manifest.json'] + [f'{n}/{f}' for n in MODELS for f in
                                ('weights.bin', 'reference.json', 'incremental_reference.json')]
    hashes = {n:file_sha(artifacts/n) for n in names}
    require(all(hashes[n] == pins[n] for n in names), 'frozen artifact hash mismatch')
    return hashes


def run(exe, weights, mode, ids, vocab):
    p = subprocess.run([str(exe), str(weights), mode, *map(str,ids)], capture_output=True,
                       text=True, check=True)
    y = json.loads(p.stdout)
    require(set(y)=={'shape','values'}, 'unexpected output schema')
    rows = len(ids) if mode=='forward' else 1
    require(y['shape']==[rows,vocab] and len(y['values'])==rows*vocab, 'output shape')
    require(all(math.isfinite(v) for v in y['values']), 'nonfinite logits')
    return y


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def verify(artifacts, exe):
    hashes = inputs(artifacts)
    manifest = json.loads((artifacts/'manifest.json').read_text(encoding='utf-8'))
    results, consistency = [], []
    for name in MODELS:
        root = artifacts/name
        w = root/'weights.bin'
        cfg = manifest['models'][name]['config']
        vocab, ctx = cfg['vocab_size'], cfg['context']
        official = json.loads((root/'reference.json').read_text(encoding='utf-8'))
        incremental = json.loads((root/'incremental_reference.json').read_text(encoding='utf-8'))
        require(official['config']==incremental['config']==cfg, 'config mismatch')
        require((incremental['atol'],incremental['rtol'],incremental['dtype'])==(ATOL,RTOL,'float32'), 'reference policy')
        require(len(official['entries'])==5 and len(incremental['cases'])==(6 if name=='trained' else 4), 'reference count')
        for family, entries, key in [('official',official['entries'],'last_logits'),
                                      ('incremental_prefill',incremental['cases'],'prefill_logits')]:
            for i, entry in enumerate(entries):
                ids=entry['prompt']; ref=entry[key]
                require(0<len(ids)<=ctx and all(type(t) is int and 0<=t<vocab for t in ids), 'invalid reference tokens')
                y=run(exe,w,'prefill',ids,vocab)
                metrics=compare(y,{'shape':[1,vocab],'values':ref},ATOL,RTOL)
                a,b=argmax(y['values']),argmax(ref)
                require(a==b, f'{name} {family} {i}: argmax mismatch')
                if family=='official': require(b==entry['greedy'][0], 'official first greedy mismatch')
                results.append({'model':name,'family':family,'index':i,'tokens':ids,
                                'argmax':a,'reference_argmax':b,**metrics})
                print(f'PASS: {name} {family}[{i}] N={len(ids)} max abs={metrics["max_abs"]:.9g} argmax={a}')
        # Full-context forward, prefix invariance and last-row equivalence.
        entry=next(e for e in official['entries'] if len(e['prompt'])==ctx)
        ids=entry['prompt']; full=run(exe,w,'forward',ids,vocab)
        last=run(exe,w,'prefill',ids,vocab)
        repeat=run(exe,w,'prefill',ids,vocab)
        require(last==repeat,'prefill not deterministic')
        m=compare({'shape':[1,vocab],'values':full['values'][-vocab:]},last,ATOL,RTOL)
        prefix_ids=ids[:min(8,ctx-1)]
        prefix=run(exe,w,'forward',prefix_ids,vocab)
        prefix_m=compare({'shape':prefix['shape'],'values':full['values'][:len(prefix['values'])]},prefix,ATOL,RTOL)
        consistency.append({'model':name,'context':ctx,'full_shape':full['shape'],
                            'last_row':m,'prefix_length':len(prefix_ids),'prefix':prefix_m,
                            'repeat_exact':True})
        # Diagnostic CLI rejection. No malformed request may produce logits.
        for invalid in ([],[-1],[vocab], [0]*(ctx+1), ['1junk']):
            p=subprocess.run([str(exe),str(w),'prefill',*map(str,invalid)],capture_output=True,text=True)
            require(p.returncode!=0 and not p.stdout.strip(),'invalid prompt accepted')
        print(f'PASS: {name}: full context {ctx}, prefix and last-row consistency, deterministic repeat, 5 invalid prompts rejected')
    return {'schema_version':1,'platform':platform.platform(),'python':platform.python_version(),
            'executable_sha256':file_sha(exe),'artifact_sha256':hashes,
            'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},
            'atol':ATOL,'rtol':RTOL,'cases':results,'consistency':consistency,
            'vectors_verified':len(results),'values_verified':sum(x['values'] for x in results),
            'max_abs':max(x['max_abs'] for x in results),
            'max_tolerance_fraction':max(x['max_tolerance_fraction'] for x in results)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F04_T03_forward_windows.json')
    a=p.parse_args(); require(not a.out.exists(),f'report exists: {a.out}; use --out for another run')
    exe=a.build_dir/('data_cpu_transformer_cli.exe' if platform.system()=='Windows' else 'data_cpu_transformer_cli')
    r=verify(a.artifacts.resolve(),exe.resolve())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(f'PASS: {r["vectors_verified"]} reference vectors, {r["values_verified"]} logits; max abs={r["max_abs"]:.9g}; report: {a.out}')

if __name__=='__main__':main()
