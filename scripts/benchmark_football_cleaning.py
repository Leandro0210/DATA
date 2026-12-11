#!/usr/bin/env python3
"""Benchmark cleaning in memory, including pool startup but excluding input/output I/O."""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import clean_football as c


def fingerprint(accepted, audit):
    return {'articles': c.digest(c.jsonl(accepted)), 'decisions': c.digest(c.jsonl(audit))}


def summarize(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values),
            'stdev': statistics.stdev(values) if len(values)>1 else 0.0}


def benchmark(records, policy, counts, runs, warmup):
    samples = {n: [] for n in counts}
    expected = None
    for i in range(warmup + runs):
        # Alternate traversal direction to reduce systematic order effects.
        for n in (counts if i % 2 == 0 else counts[::-1]):
            start = time.perf_counter()
            accepted, audit, times = c.process(records, policy, n)
            total = time.perf_counter()-start
            actual = fingerprint(accepted, audit)
            if expected is None:
                expected = actual
            if actual != expected:
                raise ValueError(f'Output mismatch for workers={n}, round={i}')
            if i >= warmup:
                samples[n].append(dict(times, processing_seconds=total))
        print(f'round {i+1}/{warmup+runs} OK', flush=True)
    stats = {str(n): {key: summarize([s[key] for s in samples[n]]) for key in samples[n][0]} for n in counts}
    for n in counts:
        for key in ('prepare_seconds','processing_seconds'):
            speed = stats['1'][key]['median']/stats[str(n)][key]['median']
            stats[str(n)][key].update(speedup=speed, efficiency_percent=100*speed/n)
    return {'samples': samples, 'statistics': stats, 'fingerprint': expected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=c.ROOT/'data/raw/football')
    p.add_argument('--config', type=Path, default=c.ROOT/'configs/football_cleaning_reviewed.json')
    p.add_argument('--workers', type=int, nargs='+', default=[1,2,4])
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    if min(a.workers)<1 or len(set(a.workers))!=len(a.workers) or 1 not in a.workers or a.runs<1 or a.warmup<0:
        p.error('Use unique positive worker counts including 1, positive runs and nonnegative warmup.')
    out=a.out.resolve(); raw=a.raw.resolve()
    if out==raw or raw in out.parents or out.exists():
        p.error('Output must be a new file outside raw; do not overwrite evidence.')
    policy=c.load(a.config); c.validate_policy(policy)
    records, manifest=c.read_raw(raw)
    try:
        base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=c.ROOT,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        base,dirty=None,None
    data={'scope':'c.process: preparation including spawn, serial deduplication, no disk I/O or output hashing',
          'runs':a.runs,'warmup_per_workers':a.warmup,'worker_counts':a.workers,
          'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'python':sys.version,
          'base_commit':base,'working_tree_dirty':dirty,
          'cleaner_sha256':c.digest(Path(c.__file__).read_bytes()),'benchmark_sha256':c.digest(Path(__file__).read_bytes()),
          'raw_articles_sha256':manifest['files']['articles.jsonl'],'raw_manifest_sha256':c.digest((raw/'manifest.json').read_bytes()),
          'raw_documents':len(records),'raw_text_bytes':manifest['text_bytes'], 'policy_sha256':c.digest(c.encoded_json(policy))}
    data.update(benchmark(records,policy,a.workers,a.runs,a.warmup))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as f: json.dump(data,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps(data['statistics'],indent=2)); print('Evidence:',out)


if __name__=='__main__': main()
