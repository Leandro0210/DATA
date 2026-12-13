"""Summarize an Nsight Systems SQLite export, restricted to synchronized NVTX phases."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def audit(path):
    # Connection's own context manager only manages transactions, not lifetime.
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required={'NVTX_EVENTS','StringIds','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'}
        if not required<=tables:raise ValueError(f'missing trace tables: {required-tables}')
        strings=dict(db.execute('SELECT id,value FROM StringIds'))
        cols={r[1] for r in db.execute('PRAGMA table_info(NVTX_EVENTS)')}
        ranges={}
        for row in db.execute('SELECT * FROM NVTX_EVENTS WHERE end > start'):
            name=(row['text'] if 'text' in cols else None) or (strings.get(row['textId']) if 'textId' in cols else None)
            if name in ('prefill','decode'):
                if name in ranges:raise ValueError('duplicate phase '+name)
                ranges[name]=(row['start'],row['end'],row['globalTid'])
        if set(ranges)!={'prefill','decode'} or ranges['prefill'][1]>ranges['decode'][0] or ranges['prefill'][2]!=ranges['decode'][2]:raise ValueError('missing/overlapping NVTX phases')
        result={}
        for phase,(a,b,tid) in ranges.items():
            api={}
            for r in db.execute('SELECT nameId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start>=? AND end<=?',(tid,a,b)):
                name=strings.get(r['nameId'],str(r['nameId']));v=api.setdefault(name,{'calls':0,'duration_ns':0});v['calls']+=1;v['duration_ns']+=r['end']-r['start']
            kernels=list(db.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?',(a,b)))
            if not api or not kernels:raise ValueError('empty API/kernel phase '+phase)
            copies=list(db.execute('SELECT start,end,bytes,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?',(a,b)))
            if not copies:raise ValueError('empty memcpy phase '+phase)
            memcpy={}
            for r in copies:
                v=memcpy.setdefault(str(r['copyKind']),{'calls':0,'bytes':0,'duration_ns':0});v['calls']+=1;v['bytes']+=r['bytes'];v['duration_ns']+=r['end']-r['start']
            # Union of kernel/copy intervals avoids double-counting overlap. This is activity observed in the trace, not hardware utilization.
            intervals=sorted([(r['start'],r['end']) for r in kernels+copies]);covered=0;end=a
            for x,y in intervals:
                covered+=max(0,y-max(x,end));end=max(end,y)
            result[phase]={'wall_ns':b-a,'kernel_calls':len(kernels),'kernel_sum_ns':sum(r['end']-r['start'] for r in kernels),'gpu_kernel_copy_union_ns':covered,'uncovered_ns':b-a-covered,'malloc_calls':sum(v['calls'] for k,v in api.items() if k.startswith(('cudaMalloc','cudaMallocAsync'))),'free_calls':sum(v['calls'] for k,v in api.items() if k.startswith('cudaFree')),'sync_calls':sum(v['calls'] for k,v in api.items() if k.startswith(('cudaDeviceSynchronize','cudaStreamSynchronize','cudaEventSynchronize'))),'runtime_api':api,'copies_by_cupti_kind':memcpy}
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(a.sqlite);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n',encoding='utf-8');print(json.dumps(r,indent=2,sort_keys=True))
if __name__=='__main__':main()
