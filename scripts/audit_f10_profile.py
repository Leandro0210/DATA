"""Independent analysis of synchronized NVTX intervals and equal-history FP32 captures."""
import argparse, json, math, sqlite3, struct
from contextlib import closing
from pathlib import Path
PHASES={'tokenize':1,'prefill':1,'decode':8,'sample':9}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def union(intervals):
    total=0;end=None
    for a,b in sorted(intervals):
        require(b>=a,'invalid interval')
        total+=b-a if end is None else max(0,b-max(a,end));end=b if end is None else max(end,b)
    return total

def audit_trace(path, backend):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required={'NVTX_EVENTS','StringIds','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY'}
        require(required<=tables,'missing trace tables '+str(required-tables))
        strings=dict(db.execute('SELECT id,value FROM StringIds'));cols={r[1] for r in db.execute('PRAGMA table_info(NVTX_EVENTS)')}
        ranges=[]
        for r in db.execute('SELECT * FROM NVTX_EVENTS WHERE end > start ORDER BY start'):
            name=(r['text'] if 'text' in cols else None) or (strings.get(r['textId']) if 'textId' in cols else None)
            if name in PHASES:ranges.append((name,r['start'],r['end'],r['globalTid']))
        require(len(ranges)==sum(PHASES.values()),'NVTX count')
        require([r[0] for r in ranges]==['tokenize','prefill','sample']+['decode','sample']*8,'NVTX order')
        require(len({r[3] for r in ranges})==1 and all(x[2]<=y[1] for x,y in zip(ranges,ranges[1:])),'NVTX owner/overlap')
        result={k:dict(ranges=0,wall_ns=0,kernel_calls=0,kernel_sum_ns=0,kernel_union_ns=0,copy_calls=0,copy_sum_ns=0,copy_union_ns=0,gpu_kernel_copy_union_ns=0,kernel_copy_overlap_ns=0,uncovered_ns=0,malloc_calls=0,free_calls=0,sync_calls=0,launch_calls=0,runtime_api={},copies_by_cupti_kind={}) for k in PHASES}
        def query(table,a,b):
            return list(db.execute(f'SELECT * FROM {table} WHERE start < ? AND end > ?',(b,a)))
        for name,a,b,tid in ranges:
            z=result[name];z['ranges']+=1;z['wall_ns']+=b-a
            kernels=query('CUPTI_ACTIVITY_KIND_KERNEL',a,b);copies=query('CUPTI_ACTIVITY_KIND_MEMCPY',a,b)
            # Synchronized ranges must contain complete GPU activities; do not silently attribute crossings.
            require(all(a<=r['start']<=r['end']<=b for r in kernels+copies),'GPU activity crosses synchronized phase '+name)
            ki=[(r['start'],r['end']) for r in kernels];ci=[(r['start'],r['end']) for r in copies]
            ku,cu,all_u=union(ki),union(ci),union(ki+ci)
            z['kernel_calls']+=len(ki);z['copy_calls']+=len(ci);z['kernel_sum_ns']+=sum(y-x for x,y in ki);z['copy_sum_ns']+=sum(y-x for x,y in ci)
            z['kernel_union_ns']+=ku;z['copy_union_ns']+=cu;z['gpu_kernel_copy_union_ns']+=all_u;z['kernel_copy_overlap_ns']+=ku+cu-all_u;z['uncovered_ns']+=b-a-all_u
            for r in copies:
                v=z['copies_by_cupti_kind'].setdefault(str(r['copyKind']),dict(calls=0,bytes=0,duration_ns=0));v['calls']+=1;v['bytes']+=r['bytes'];v['duration_ns']+=r['end']-r['start']
            for r in db.execute('SELECT nameId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start>=? AND end<=?',(tid,a,b)):
                api=strings.get(r['nameId'],str(r['nameId']));v=z['runtime_api'].setdefault(api,dict(calls=0,duration_ns=0));v['calls']+=1;v['duration_ns']+=r['end']-r['start']
                for key,prefix in [('malloc_calls',('cudaMalloc',)),('free_calls',('cudaFree',)),('sync_calls',('cudaDeviceSynchronize','cudaStreamSynchronize','cudaEventSynchronize')),('launch_calls',('cudaLaunch',))]:
                    if api.startswith(prefix):z[key]+=1
        require(result['prefill']['kernel_calls']>0 and result['decode']['kernel_calls']>0,'missing GPU work')
        if backend=='torch':require(result['sample']['kernel_calls']>0,'missing Torch sampling GPU work')
        require(result['tokenize']['kernel_calls']==0,'unexpected tokenize GPU work')
        return result

def parse_log(path,b):
    lines=path.read_text(encoding='utf-8',errors='replace').splitlines()
    p=[list(map(int,l.split()[1:])) for l in lines if l.startswith('prompt ')]
    c=[int(l.split()[1]) for l in lines if l.startswith('cache ')]
    s=[list(map(int,l.split()[1:])) for l in lines if l.startswith('sample ')]
    require(len(p)==len(c)==1 and len(s)==9 and all(len(x)==b for x in s),'capture metadata')
    require('PASS: forced-history profile' in lines,'worker did not finish')
    return p[0],c[0],s

def audit_pair(folder,b,merges,prompt):
    from verify_generation import encode,read_merges
    from verify_sampling import probabilities,select
    expected=encode(prompt.read_bytes(),read_merges(merges));n=len(expected)
    require(0<n<=248,'prompt length')
    rows=[];samples=[]
    for backend in ('data','torch'):
        prefix=folder/f'{backend}_b{b}';ids,cache,chosen=parse_log(prefix.with_suffix('.log'),b)
        require(ids==expected and cache==b*3164160,'prompt/cache mismatch')
        raw=prefix.with_suffix('.fp32').read_bytes();require(len(raw)==9*b*1024*4,'capture length')
        x=list(struct.iter_unpack('<1024f',raw));require(all(math.isfinite(v) for row in x for v in row),'nonfinite logits')
        for j in range(9):
            for s in range(b):
                u=((37+13*s+17*j)%97+1)/100
                require(chosen[j][s]==select(probabilities(x[j*b+s],1.,0,.9),u),'sample decision mismatch')
        rows.append(x);samples.append(chosen)
    max_abs=0.;max_rel=0.;max_fraction=0.;argmax_mismatches=0
    for a,c in zip(*rows):
        argmax_mismatches+=int(max(range(1024),key=a.__getitem__)!=max(range(1024),key=c.__getitem__))
        for x,y in zip(a,c):
            e=abs(x-y);tol=.001+.0001*abs(y);require(e<=tol,'FP32 tolerance exceeded')
            max_abs=max(max_abs,e);max_rel=max(max_rel,e/max(abs(y),1e-12));max_fraction=max(max_fraction,e/tol)
    return dict(batch=b,prompt_tokens=n,forced_decode_steps=8,compared_logits=9*b*1024,independently_checked_samples=18*b,max_abs=max_abs,max_relative_with_floor_1e_12=max_rel,max_tolerance_fraction=max_fraction,argmax_mismatches=argmax_mismatches,sampled_id_mismatches=sum(x!=y for a,c in zip(*samples) for x,y in zip(a,c)))

def audit_folder(folder,merges):
    result={'scope':'instrumented, synchronized fixed-history diagnostic; not benchmark medians','profiles':{},'correctness':[]}
    for b in (1,16):
        result['correctness'].append(audit_pair(folder,b,merges,folder/'prompt.txt'))
        for backend in ('data','torch'):
            base=folder/f'{backend}_b{b}';require(base.with_suffix('.nsys-rep').stat().st_size>0,'missing raw report')
            result['profiles'][base.name]=audit_trace(base.with_suffix('.sqlite'),backend)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--merges',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=audit_folder(a.folder,a.merges);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(r['correctness'],indent=2));print('PASS: four independent timeline audits')
if __name__=='__main__':main()
