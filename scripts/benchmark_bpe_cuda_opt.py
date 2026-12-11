"""Real Colab CPU/GPU comparison on the frozen train corpus, no synthetic timings."""
import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from train_bpe_cpu import ROOT, DATA, PIN, verify_train, require, digest
from benchmark_bpe_cpu import REFERENCE, REPORT, METRICS


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build_cuda')
    p.add_argument('--runs',type=int,default=10)
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--workers',type=int,nargs='+',default=[1,2])
    p.add_argument('--out',type=Path,default=ROOT/'docs/evidence/F02_T04_colab_benchmark.json')
    args=p.parse_args()
    require(args.runs>=1 and args.warmup>=0,'invalid runs')
    require(len(set(args.workers))==len(args.workers) and all(1<=w<=16 for w in args.workers),'invalid workers')
    out=args.out.resolve();require(not out.exists() and out!=DATA and DATA not in out.parents,'output exists or overlaps dataset')
    manifest=verify_train(DATA,PIN);expected=json.loads(REPORT.read_text(encoding='utf-8'));ref=REFERENCE.read_bytes()
    require(digest(ref)==expected['merge_sha256'],'reference hash mismatch')
    require(expected['input_train_sha256']==manifest['files']['train.txt'] and expected['input_offsets_sha256']==manifest['files']['train.offsets.tsv'],'wrong frozen corpus')
    require(expected['documents']==manifest['splits']['train']['documents'] and expected['input_tokens']==manifest['splits']['train']['text_bytes'],'reference counts mismatch')
    smi=command('nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv,noheader')
    require('T4' in smi and '7.5' in smi,'expected T4 SM 7.5; select T4 runtime')
    configs=[('cpu_seq','data_bpe_cli','cpu_seq',[]),*[(f'cpu_mt_{w}','data_bpe_mt_cli','cpu_mt',[str(w)]) for w in args.workers],('cuda_naive','data_bpe_cuda_cli','cuda_naive',[]),('cuda_opt','data_bpe_cuda_opt_cli','cuda_opt',[])]
    configs=[(n,(args.build_dir/e).resolve(),b,extra) for n,e,b,extra in configs]
    for _,exe,_,_ in configs:require(exe.is_file(),f'missing {exe}')
    rng=random.Random(1337);samples={n:[] for n,_,_,_ in configs};warmups={n:[] for n,_,_,_ in configs};order=[]
    with tempfile.TemporaryDirectory(prefix='data_cuda_bpe_') as td:
        model=Path(td)/'merges.tsv'
        for i in range(args.runs+args.warmup):
            run=configs[:];rng.shuffle(run);order.append([x[0] for x in run])
            for name,exe,backend,extra in run:
                t=time.perf_counter();result=subprocess.run([str(exe),'train',str(DATA/'train.txt'),str(DATA/'train.offsets.tsv'),'1024',str(model),*extra],capture_output=True,text=True)
                wall=time.perf_counter()-t
                if result.returncode:raise RuntimeError(f'{name}: {result.stderr}')
                row=json.loads(result.stdout);row['subprocess_wall_seconds']=wall
                require(row['backend']==backend and (not extra or row['workers']==int(extra[0])),'wrong backend/workers')
                require(model.read_bytes()==ref,f'{name}: merges differ')
                for key in ('documents','vocab_size','merges','input_tokens','output_tokens'):require(row[key]==expected[key],f'{name}: {key} differs')
                require(all(isinstance(row[k],(int,float)) and 0<=row[k]<float('inf') for k in METRICS),'invalid timing')
                row['merge_sha256']=digest(ref);(warmups if i<args.warmup else samples)[name].append(row)
                print(f'{i+1}/{args.runs+args.warmup} {name}: {row["training_seconds"]:.6f} s | exact merges PASS',flush=True)
    stats={n:{k:{'median':statistics.median(v),'min':min(v),'max':max(v),'stdev':statistics.stdev(v) if len(v)>1 else 0.0} for k in METRICS for v in [[r[k] for r in rows]]} for n,rows in samples.items()}
    for name,st in stats.items():
        for k in ('training_seconds','subprocess_wall_seconds'):
            st[k]['speedup_vs_cpu_seq']=stats['cpu_seq'][k]['median']/st[k]['median'] if st[k]['median']>0 else None
    for st in stats.values():
        for k in ('training_seconds','subprocess_wall_seconds'):
            st[k]['speedup_vs_cuda_naive']=stats['cuda_naive'][k]['median']/st[k]['median'] if st[k]['median']>0 else None
    files=['include/data/bpe_cuda_opt.hpp','src/tokenizer/bpe_cuda_opt.cu','src/tokenizer/bpe_cuda_opt_cli.cpp','tests/cuda/test_bpe_cuda_opt.cpp','scripts/benchmark_bpe_cuda_opt.py','CMakeLists.txt','include/data/bpe_cuda.hpp','src/tokenizer/bpe_cuda.cu','src/tokenizer/bpe_cuda_cli.cpp','tests/cuda/test_bpe_cuda.cpp','scripts/benchmark_bpe_cuda.py','src/tokenizer/bpe.cpp','src/tokenizer/bpe_mt.cpp']
    bundle=ROOT/'COLAB_BUNDLE_MANIFEST.json'
    report=dict(schema_version=1,runs=args.runs,warmup_per_configuration=args.warmup,order_seed=1337,order=order,platform=platform.platform(),cpu=command('lscpu'),logical_cpus=os.cpu_count(),python=platform.python_version(),gpu=smi,nvcc=command('nvcc','--version'),compiler=command('g++','--version'),bundle_manifest_sha256=digest(bundle.read_bytes()) if bundle.exists() else None,source_sha256={f:digest((ROOT/f).read_bytes()) for f in files},executable_sha256={n:digest(e.read_bytes()) for n,e,_,_ in configs},input_train_sha256=manifest['files']['train.txt'],input_offsets_sha256=manifest['files']['train.offsets.tsv'],merge_sha256=digest(ref),correctness='exact TSV bytes and counts on every run',timing_scope='training includes trainer allocations/cleanup and GPU H2D/D2H, excludes reading corpus and saving model; GPU stage times synchronized host wall, histogram includes zeroing, argmax includes scalar copy, compact includes scan/scatter and scalar copy; subprocess wall includes I/O/startup',samples=samples,warmups=warmups,statistics=stats)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(stats,indent=2));print('Evidence:',out)

if __name__=='__main__':main()
