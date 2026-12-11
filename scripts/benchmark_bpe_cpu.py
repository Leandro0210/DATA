"""Compare CPU seq and CPU MT on frozen train, with exact reference model validation."""
import argparse
import hashlib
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

REFERENCE = ROOT / 'models/bpe/cpu_seq/merges.tsv'
REPORT = ROOT / 'docs/evidence/F02_T01_cpu_seq_reported.json'
METRICS = ('histogram_seconds', 'argmax_seconds', 'compact_seconds',
           'training_seconds', 'subprocess_wall_seconds')

def execute(exe, workers, dataset, output, reference, expected):
    args = [str(exe), 'train', str(dataset/'train.txt'),
            str(dataset/'train.offsets.tsv'), str(expected['vocab_size']), str(output)]
    if workers is not None:
        args.append(str(workers))
    start = time.perf_counter()
    p = subprocess.run(args, check=True, capture_output=True, text=True)
    wall = time.perf_counter()-start
    row = json.loads(p.stdout)
    row['subprocess_wall_seconds'] = wall
    require(output.read_bytes() == reference, 'merge bytes differ from sequential reference')
    require(row['backend'] == ('cpu_seq' if workers is None else 'cpu_mt'), 'backend mismatch')
    if workers is not None:
        require(row['workers'] == workers, 'worker mismatch')
    for key in ('documents','vocab_size','merges','input_tokens','output_tokens'):
        require(row[key] == expected[key], f'{key} mismatch')
    require(all(isinstance(row[k],(float,int)) and 0 <= row[k] < float('inf') for k in METRICS), 'invalid time')
    row['merge_sha256'] = digest(reference)
    return row

def summarize(samples):
    result = {}
    for name, rows in samples.items():
        result[name] = {}
        for key in METRICS:
            values = [r[key] for r in rows]
            result[name][key] = dict(median=statistics.median(values), min=min(values), max=max(values), stdev=statistics.stdev(values) if len(values)>1 else 0.0)
    for name, stats in result.items():
        p = 1 if name == 'cpu_seq' else int(name.split('_')[-1])
        for key in ('training_seconds','subprocess_wall_seconds'):
            baseline = result['cpu_seq'][key]['median']
            t = stats[key]['median']
            speedup = baseline/t if t > 0 else None
            stats[key].update(speedup=speedup, efficiency_percent=100*speedup/p if speedup is not None else None)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', nargs='+', type=int, default=[1,2,4,8,16])
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--build-dir', type=Path, default=ROOT/'build')
    parser.add_argument('--out', type=Path, default=ROOT/'docs/evidence/F02_T02_cpu_benchmark.json')
    args = parser.parse_args()
    require(args.runs >= 1 and args.warmup >= 0, 'invalid runs/warmup')
    require(len(set(args.workers)) == len(args.workers) and all(1<=w<=16 for w in args.workers), 'workers must be unique and 1..16')
    out = args.out.resolve()
    require(not out.exists(), 'output already exists; choose another --out')
    require(out != DATA and DATA not in out.parents, 'output must not overlap dataset')
    m = verify_train(DATA, PIN)
    expected = json.loads(REPORT.read_text(encoding='utf-8'))
    ref = REFERENCE.read_bytes()
    require(digest(ref) == expected['merge_sha256'], 'versioned model hash mismatch')
    require(expected['input_train_sha256'] == m['files']['train.txt'] and expected['input_offsets_sha256'] == m['files']['train.offsets.tsv'], 'reference training input mismatch')
    require(expected['documents']==m['splits']['train']['documents'] and expected['input_tokens']==m['splits']['train']['text_bytes'], 'reference statistics mismatch')
    ext = '.exe' if os.name == 'nt' else ''
    seq = (args.build_dir/('data_bpe_cli'+ext)).resolve()
    mt = (args.build_dir/('data_bpe_mt_cli'+ext)).resolve()
    require(seq.is_file() and mt.is_file(), 'compiled executables missing')
    configs = [('cpu_seq',seq,None)] + [(f'cpu_mt_{w}',mt,w) for w in args.workers]
    samples = {name:[] for name,_,_ in configs}
    warmups = {name:[] for name,_,_ in configs}
    order_log = []
    rng = random.Random(1337)
    # Launch one process at a time. Randomize order per round reproducibly.
    with tempfile.TemporaryDirectory(prefix='data_bpe_bench_') as tmp:
        model = Path(tmp)/'merges.tsv'
        for i in range(args.warmup+args.runs):
            order = configs[:]; rng.shuffle(order)
            order_log.append([name for name,_,_ in order])
            for name,exe,w in order:
                row = execute(exe,w,DATA,model,ref,expected)
                (warmups if i<args.warmup else samples)[name].append(row)
                print(f'{i+1}/{args.warmup+args.runs} {name}: {row["training_seconds"]:.6f} s | exact merges PASS',flush=True)
    stats = summarize(samples)
    report = dict(schema_version=1, runs=args.runs, warmup_per_configuration=args.warmup,
                  order_seed=1337, order=order_log, platform=platform.platform(),
                  cpu=platform.processor(), logical_cpus=os.cpu_count(), python=platform.python_version(),
                  git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  git_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
                  executable_sha256={'cpu_seq':digest(seq.read_bytes()),'cpu_mt':digest(mt.read_bytes())},
                  input_train_sha256=m['files']['train.txt'], input_offsets_sha256=m['files']['train.offsets.tsv'],
                  merge_sha256=digest(ref), correctness='exact TSV bytes and token counts per run',
                  timing_scope='training_seconds includes trainer setup and pool shutdown, excludes corpus loading and model saving; wall includes subprocess and I/O; histogram includes private reduction for MT',
                  samples=samples, warmups=warmups, statistics=stats)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(stats,indent=2))
    print('Evidence:',out)

if __name__ == '__main__':
    main()
