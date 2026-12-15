#!/usr/bin/env python3
"""Reproduce the F10-T04 synthesis from immutable, previously audited evidence."""
import argparse
import csv
import hashlib
import html
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK, BW = 8100.0, 320.0  # decimal GFLOP/s, GB/s
SPEC = 'https://www.nvidia.com/en-us/data-center/tesla-t4/'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load(root):
    base = root / 'docs/evidence'
    pins = read_json(base / 'F10_T04_source_pins.json')
    need(pins['base_merge'] == '732f75f', 'base identity')
    need(len(pins['canonical_json_sha256']) == 11 and len(pins['archive_sha256']) == 10, 'pin coverage')
    sources = {}
    for name, expected in pins['canonical_json_sha256'].items():
        obj = read_json(base / name)
        need(digest(canonical(obj)) == expected, f'changed validation record: {name}')
        sources[name.removesuffix('_validation.json')] = obj
    for name, expected in pins['archive_sha256'].items():
        need(digest((base / name).read_bytes()) == expected, f'changed archive: {name}')
    print('PASS: 11 validation records and 10 original archive hashes')
    with zipfile.ZipFile(base / "F10_T03B_ColabEvidence.zip") as z:
        sources["raw_complementary"] = {k: json.loads(z.read(f"measurements/{k}.json")) for k in ("attention", "bpe", "serving")}
    return sources, pins


def stats(value):
    if isinstance(value, dict):
        return {k: value[k] for k in ('median', 'p05', 'p95', 'minimum', 'maximum') if k in value}
    return {'median': value}


def distribution(values):
    values = sorted(values)
    need(len(values) == 10 and all(math.isfinite(x) and x > 0 for x in values), 'ten positive formal measurements')
    def q(p):
        i = (len(values) - 1) * p
        lo = int(i); hi = min(lo + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (i - lo)
    return dict(median=statistics.median(values), p05=q(.05), p95=q(.95), minimum=values[0], maximum=values[-1])


def checked_dist(values, expected):
    result = distribution(values)
    need(math.isclose(result['median'], expected, rel_tol=1e-12, abs_tol=1e-12), 'raw median mismatch')
    return result


def metric(scenario, case, backend, measure, unit, value, source, runs=10):
    return dict(scenario=scenario, case=case, backend=backend, measure=measure,
                unit=unit, source=source, runs=runs, **stats(value))


def point(label, family, backend, flops, byte_count, ms, source, assumption):
    need(flops > 0 and byte_count > 0 and ms > 0, 'roofline inputs')
    ai = flops / byte_count
    gflops = flops / (ms * 1e6)
    roof = min(PEAK, BW * ai)
    return dict(label=label, family=family, backend=backend, source=source,
                flops=flops, modeled_bytes=byte_count, arithmetic_intensity=ai,
                latency_ms=ms, achieved_useful_gflops=gflops,
                modeled_effective_gbs=byte_count / (ms * 1e6),
                modeled_roof_gflops=roof, peak_fp32_fraction=gflops / PEAK,
                modeled_roof_fraction=gflops / roof,
                ideal_regime='memory-side' if ai < PEAK / BW else 'compute-side',
                assumption=assumption)


def visible_pairs(n, w):
    w = min(n, w) if w else n
    return w * n - w * (w - 1) // 2


def crossovers(values):
    """Only adjacent observed changes, never interpolation."""
    values = sorted(values)
    return [{'lower': x, 'upper': y, 'ratio_lower': a, 'ratio_upper': b}
            for (x, a), (y, b) in zip(values, values[1:]) if (a > 1 > b) or (a < 1 < b)]


def consolidate(s):
    rows, roof, profile = [], [], []
    add = lambda *args: rows.append(metric(*args))
    u = s['F10_T01']['colab_summary']['groups']
    scale = s['F10_T02']['colab_summary']['groups']
    natural = s['F10_T03A']['natural_summary']['groups']
    b = s['F10_T03B']
    raw = s['raw_complementary']
    for k in ('attention','bpe','serving'): need(raw[k]['summary']==b[k], 'raw summary mismatch '+k)
    attention_raw = {(g['n'],g['window'],g['backend']):g for g in raw['attention']['groups']}
    serving_raw = {(g['backend'],g['policy']):g['rounds'] for g in raw['serving']['data']}
    serving_raw[('torch-cuda','fifo')] = raw['serving']['torch']['rounds']
    for g in natural:
        scenario = g['case'].split('-')[0]
        add(scenario, g['case'], g['backend'], 'latency', 'ms/step', g['latency_ms'], 'F10_T03A')
        add(scenario, g['case'], g['backend'], 'throughput', 'IDs/s' if scenario == 'S5' else 'tokens/s', g['tokens_s'], 'F10_T03A')
        batch=16 if g['case']=='S2-B16' else 64 if g['case']=='S5-B64' else 1
        if scenario in ('S1','S2','S5'):
            add(scenario,g['case'],g['backend'],'amortized_latency','ms/ID' if scenario=='S5' else 'ms/token',{k:v/batch for k,v in stats(g['latency_ms']).items()},'F10_T03A')
    for g in scale:
        case, backend = g['case'], g['backend']
        scenario = 'S3' if case.startswith('d1024') and '-prefill-' in case else 'scaling'
        add(scenario, case, backend, 'latency', 'ms/step', g['latency_ms'], 'F10_T02')
        add(scenario, case, backend, 'throughput', 'tokens/s', g['tokens_s'], 'F10_T02')
        add(scenario, case, backend, 'persistent_cache', 'bytes', g['cache_bytes'], 'F10_T02')
    for g in b['attention']['groups']:
        case = f"N{g['n']}-W{g['window']}"
        a=attention_raw[(g['n'],g['window'],g['backend'])]; need(a['warmup']==2 and a['runs']==10 and len(a['times_ns'])==12,'attention rounds')
        add('S4', case, g['backend'], 'latency', 'ms', checked_dist([v/1e6 for v in a['times_ns'][2:]],g['median_ms']), 'F10_T03B')
        if g['backend'] in ('CUDA-opt', 'CUDA-naive', 'Torch-GPU'):
            # Useful causal QK and PV only; excludes score mask/softmax, may be dense in backend.
            n, d, w = g['n'], g['d'], g['window']
            roof.append(point(case, 'attention', g['backend'], 4*d*visible_pairs(n,w), 4*4*n*d,
                              g['median_ms'], 'F10_T03B', 'Useful QK/PV FLOPs; ideal Q,K,V,O payload once; excludes intermediates, softmax, actual DRAM.'))
    for g in b['bpe']['groups']:
        rr=[x for x in raw['bpe']['rows'] if x['backend']==g['backend'] and not x['warmup']]
        add('S6', '768-merges', g['backend'], 'training', 's', checked_dist([x['training_seconds'] for x in rr],g['median_train_s']), 'F10_T03B')
        add('S6', '768-merges', g['backend'], 'wall', 's', checked_dist([x['subprocess_wall_seconds'] for x in rr],g['median_wall_s']), 'F10_T03B')
        need(g['output_tokens_min'] == g['output_tokens_max'], 'BPE token stability')
        add('S6', '768-merges', g['backend'], 'compression', 'bytes/token', 2575039/g['output_tokens_min'], 'F10_T03B')
    def serving(groups, scenario, source):
        for g in groups:
            case = f"clients{g['clients']}"
            backend = g['backend'] + '/' + g['policy']
            for field, measure, unit in [('median_tokens_s','throughput','tokens/s'),('median_requests_s','requests','requests/s'),('decode_occupancy','occupancy','fraction'),('cache_bytes','persistent_cache','bytes')]:
                if field not in g: continue
                val=g[field]
                if scenario=='S7' and field in ('median_tokens_s','median_requests_s'):
                    rounds=[x for x in serving_raw[(g['backend'],g['policy'])] if not x['warmup']]
                    counts=[sum(len(r['generated_ids']) for r in x['rows']) if field=='median_tokens_s' else len(x['rows']) for x in rounds]
                    val=checked_dist([n*1e9/x['elapsed_ns'] for n,x in zip(counts,rounds)],val)
                add(scenario, case, backend, measure, unit, val, source)
            for field in ('latency','ttft','itl','queue'):
                for q in ('p50_ms','p95_ms','p99_ms'):
                    add(scenario, case, backend, field+'_'+q, 'ms', g[field][q], source)
    serving(b['serving']['groups'], 'S7', 'F10_T03B')
    serving(s['F09_T04']['colab_summary']['server'], 'concurrency', 'F09_T04')
    for g in s['F09_T04']['colab_summary']['counters']:
        for field in ('mutex_ns_per_update','atomic_ns_per_update'):
            add('atomics', f"clients{g['clients']}", field.split('_')[0], 'update', 'ns', g[field], 'F09_T04')
    for g in u:
        for field in ('prefill_ms','decode_ms_per_token','total_ms','decode_tokens_s'):
            add('unified', f"N{g['prompt']}", g['backend'], field, 'tokens/s' if field.endswith('_s') else 'ms', g[field], 'F10_T01')
    for g in s['F08_T03']['colab_summary']['formal']:
        for field in ('prefill_ms','decode_ms_per_token','total_ms','decode_tokens_s'):
            add('kv-cache', f"N{g['prompt']}", g['backend'], field, 'tokens/s' if field.endswith('_s') else 'ms', g[field], 'F08_T03')
    for g in s['F07_T01']['winners']:
        m,k,n = g['prompt'],g['in'],g['out']
        roof.append(point(f"{g['operation']}-M{m}", 'linear', g['algorithm'], 2*m*k*n,
                          4*(m*k+k*n+m*n+n), g['latency_ms']['median'], 'F07_T01',
                          '2 FLOPs/MAC, ideal input+weight+bias+output payload once; no measured DRAM bytes.'))
    # Decode estimate: matrices, depthwise convolution, QK/PV only; exact useful MAC convention.
    for g in scale:
        case = g['case']
        if not case.startswith('d1024') or '-decode-' not in case or g['backend'] not in ('CUDA-batch','Torch-GPU'):
            continue
        batch = 16 if '-b16-' in case else 1
        window = 128 if '-w128-' in case else 0
        d,l,v,w = 1024,12,1024,4
        context = 2043.5  # mean of measured successive positions 2039..2048
        visible = min(context,window) if window else context
        matrix_elements = l*(12*d*d+d*w)+v*d
        flops = 2*batch*matrix_elements+4*l*batch*d*visible
        # one ideal shared matrix read, K/V reads and current K/V stores, not DRAM counter.
        bytes_ = 4*matrix_elements+8*l*batch*d*(visible+1)
        roof.append(point(case, 'decode-model', g['backend'], flops, bytes_, g['latency_ms']['median'],
                          'F10_T02','Ideal matrix payload once per batch + logical visible KV reads/current KV stores; excludes norms, activations, other traffic and cache reuse.'))
    for g in scale:
        case=g['case']
        if not case.startswith('d1024') or '-prefill-' not in case or g['backend'] not in ('CUDA-batch','Torch-GPU'):continue
        n=int(case.rsplit('-n',1)[1]); window=128 if '-w128-' in case else 0
        d,l,v,w=1024,12,1024,4
        block_elements=l*(12*d*d+d*w)
        flops=2*n*block_elements+2*v*d+4*l*d*visible_pairs(n,window)
        bytes_=4*(block_elements+v*d)+8*l*n*d
        roof.append(point(case,'prefill-model',g['backend'],flops,bytes_,g['latency_ms']['median'],'F10_T02',
                         'Ideal matrix payload once + logical KV stores; useful projection, convolution and QK/PV MACs; excludes reads/intermediates/norms/softmax; not DRAM counter.'))
    for backend, phases in s['F07_T04']['profiles'].items():
        for phase,g in phases.items():
            profile.append(dict(source='F07_T04', backend=backend, phase=phase, wall_ms=g['wall_ns']/1e6,
                kernels=g['kernel_calls'], kernel_sum_ms=g['kernel_sum_ns']/1e6,
                gpu_kernel_copy_union_ms=g['gpu_kernel_copy_union_ns']/1e6,
                uncovered_ms=g['uncovered_ns']/1e6, malloc=g['malloc_calls'],free=g['free_calls'],sync=g['sync_calls'],
                h2d_bytes=g['copies_by_cupti_kind'].get('1',{}).get('bytes',0),
                d2h_bytes=g['copies_by_cupti_kind'].get('2',{}).get('bytes',0),
                other_copy_bytes=sum(v['bytes'] for k,v in g['copies_by_cupti_kind'].items() if k not in ('1','2'))))
    def lookup(groups, **kwargs):
        result=[g for g in groups if all(g[k]==v for k,v in kwargs.items())]
        need(len(result)==1, f'group identity {kwargs}')
        return result[0]
    comparisons=[]
    for phase in ('prefill_ms','decode_ms_per_token'):
        for ref, data in [('CPU-seq','CUDA-opt'),('Torch-GPU','CUDA-opt')]:
            values=[(n,lookup(u,prompt=n,backend=ref)[phase]['median']/lookup(u,prompt=n,backend=data)[phase]['median']) for n in sorted({g['prompt'] for g in u})]
            comparisons.append(dict(source='F10_T01',phase=phase,reference=ref,data=data,x='prompt',ratios=values,brackets=crossovers(values)))
    for case,ref,dat in [('S5','Torch-GPU','CPU-seq'),('S5','Torch-CPU','CPU-seq')]:
        values=[(n,lookup(natural,case=f'{case}-B{n}',backend=ref)['latency_ms']['median']/lookup(natural,case=f'{case}-B{n}',backend=dat)['latency_ms']['median']) for n in (1,64)]
        comparisons.append(dict(source='F10_T03A',phase='sampling',reference=ref,data=dat,x='batch',ratios=values,brackets=crossovers(values)))
    values=[]
    for d,case in [(512,'d512-decode-b1-n500'),(768,'d768-decode-b1-n1012'),(1024,'d1024-w0-decode-b1-n2036')]:
        values.append((d,lookup(scale,case=case,backend='Torch-GPU')['latency_ms']['median']/lookup(scale,case=case,backend='CUDA-batch')['latency_ms']['median']))
    comparisons.append(dict(source='F10_T02',phase='decode full B1',reference='Torch-GPU',data='CUDA-batch',x='dimension (context/layers also change)',ratios=values,brackets=crossovers(values)))
    for w in (0,128):
        values=[(n,lookup(b['attention']['groups'],n=n,window=w,backend='Torch-GPU')['median_ms']/lookup(b['attention']['groups'],n=n,window=w,backend='CUDA-opt')['median_ms']) for n in (512,1024,2048)]
        comparisons.append(dict(source='F10_T03B',phase=f'attention W{w}',reference='Torch-GPU',data='CUDA-opt',x='sequence length',ratios=values,brackets=crossovers(values)))
    need(len([x for x in rows if x['scenario'] in {f'S{i}' for i in range(1,8)}])>100,'scoreboard coverage')
    # Compare the same case and measurement within a single evidence session.
    speedups=[]
    for sc,measure,refs in [('S1','latency',('CPU-seq','Torch-GPU')),('S2','latency',('Torch-GPU',)),('S3','latency',('Torch-GPU',)),('S4','latency',('CPU-seq','CPU-MT2','Torch-GPU')),('S5','latency',('CPU-seq','Torch-GPU')),('S6','training',('cpu_seq','hf-bytelevel')),('S7','throughput',('torch-cuda/fifo','cuda-batch/fifo'))]:
        group=[r for r in rows if r['scenario']==sc and r['measure']==measure]
        for case in sorted({r['case'] for r in group}):
            for ref in refs:
                baseline=next((r for r in group if r['case']==case and r['backend']==ref),None)
                if baseline is None:continue
                for r in group:
                    if r['case']!=case:continue
                    ratio=r['median']/baseline['median'] if measure=='throughput' else baseline['median']/r['median']
                    speedups.append(dict(scenario=sc,case=case,measure=measure,backend=r['backend'],reference=ref,speedup=ratio,source=r['source']))
    return dict(metrics=rows,roofline=roof,profile=profile,crossovers=comparisons,speedups=speedups,training_history=s['F03_T02']['history'],
                compiled=b['compiled'],training=s['F03_T02']['summary'],test=s['F03_T03']['test_metrics'],
                theoretical=dict(peak_gflops=PEAK,bandwidth_gbs=BW,ridge_flops_byte=PEAK/BW,source=SPEC),
                profiling_gap='F07_T04 B1 only; no new batch16 or Torch timeline, no measured DRAM counters. tokenize/sample NVTX coverage pending. No claim of NCU permission failure without a run.')


def csv_bytes(rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    f=io.StringIO(newline=''); w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    return f.getvalue().encode('utf-8')


def fmt(x):
    return f'{x:.4g}' if isinstance(x,float) else str(x)


def table(rows,fields):
    e=lambda x:html.escape(fmt(x))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in fields)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(r.get(k,''))+'</td>' for k in fields)+'</tr>' for r in rows)+'</tbody></table></div>'


def roof_svg(points):
    # Logarithmic coordinates; annotate family with colors, all points remain inspectable via title.
    w,h=850,470; xmin,xmax=-1,3; ymin,ymax=0,4.1
    X=lambda v:75+(math.log10(v)-xmin)/(xmax-xmin)*730
    Y=lambda v:390-(math.log10(v)-ymin)/(ymax-ymin)*345
    colors={'linear':'#2463b5','attention':'#be6a27','decode-model':'#16816b','prefill-model':'#8253ae'}
    parts=[f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Roofline modelado"><rect width="850" height="470" fill="white"/>']
    for x in (.1,1,10,100,1000):
        parts.append(f'<path d="M{X(x):.2f} 45 V390" stroke="#d9e0e8"/><text x="{X(x):.2f}" y="410" text-anchor="middle">{x:g}</text>')
    for y in (1,10,100,1000,10000):
        parts.append(f'<path d="M75 {Y(y):.2f} H805" stroke="#d9e0e8"/><text x="65" y="{Y(y)+4:.2f}" text-anchor="end">{y:g}</text>')
    ridge=PEAK/BW
    parts.append(f'<path d="M{X(.1):.2f} {Y(BW*.1):.2f} L{X(ridge):.2f} {Y(PEAK):.2f} H805" stroke="#192c45" stroke-width="3" fill="none"/>')
    for p in points:
        x,y=p['arithmetic_intensity'],p['achieved_useful_gflops'];need(.1<=x<=1000 and 1<=y<=10**ymax,'roofline plot bounds')
        parts.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="4.5" fill="{colors[p["family"]]}" opacity=".8"><title>{html.escape(p["label"]+" "+p["backend"]+" "+fmt(x)+" FLOP/B, "+fmt(y)+" GFLOP/s")}</title></circle>')
    parts.append('<text x="440" y="442" text-anchor="middle">Intensidad aritmética modelada (FLOP/byte)</text><text transform="translate(18 220) rotate(-90)" text-anchor="middle">GFLOP/s útiles (estimados / tiempo medido)</text></svg>')
    return ''.join(parts)


def bars(rows, title, key='median'):
    if not rows:return ''
    maxv=max(r[key] for r in rows); e=html.escape
    return '<h3>'+e(title)+'</h3><div class="bars">'+''.join(f'<div class="barrow"><span>{e(r["case"]+" · "+r["backend"])}</span><div class="track"><div class="fill" style="width:{100*r[key]/maxv:.3f}%"></div></div><strong>{fmt(r[key])}</strong></div>' for r in rows)+'</div>'


def line_svg(series, ylabel, xlabel, log=False, reference=None):
    points=[p for _,v in series for p in v]; xs=[p[0] for p in points]; ys=[p[1] for p in points]
    transform=math.log10 if log else lambda x:x
    tx=[transform(x) for x in xs]; ty=[transform(y) for y in ys]
    if reference is not None:ty.append(transform(reference))
    lo,hi=min(tx),max(tx); bottom,top=min(ty),max(ty); margin=max(.05,(top-bottom)*.1);bottom-=margin;top+=margin
    X=lambda x:65+640*(transform(x)-lo)/max(hi-lo,1e-10)
    Y=lambda y:245-205*(transform(y)-bottom)/(top-bottom)
    e=html.escape; colors=['#2463b5','#be6a27','#16816b']
    z=['<svg viewBox="0 0 760 310" role="img" aria-label="Curva experimental"><rect width="760" height="310" fill="white"/>']
    for x in sorted(set(xs)):z.append(f'<path d="M{X(x):.2f} 40 V245" stroke="#e0e6ee"/><text x="{X(x):.2f}" y="264" text-anchor="middle">{x}</text>')
    for i in range(5):
        y=bottom+(top-bottom)*i/4;val=10**y if log else y
        z.append(f'<path d="M65 {Y(val):.2f} H705" stroke="#e0e6ee"/><text x="57" y="{Y(val)+4:.2f}" text-anchor="end">{val:.2g}</text>')
    if reference is not None:z.append(f'<path d="M65 {Y(reference):.2f} H705" stroke="#667085" stroke-dasharray="5 4"/>')
    for i,(label,v) in enumerate(series):
        col=colors[i%len(colors)]; xy=' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in v)
        z.append(f'<polyline points="{xy}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for x,y in v:z.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="4" fill="{col}"><title>{e(label)}: {y:.6g}</title></circle>')
        z.append(f'<text x="{65+i*195}" y="22" fill="{col}">{e(label)}</text>')
    z.append(f'<text x="385" y="290" text-anchor="middle">{e(xlabel)}</text><text transform="translate(15 140) rotate(-90)" text-anchor="middle">{e(ylabel)}</text></svg>')
    return ''.join(z)


def render(result):
    rows=result['metrics']; roof=result['roofline']; profile=result['profile']; c=result['crossovers']
    text=['<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DATA | Consolidación experimental</title><style>body{font:15px/1.55 system-ui,sans-serif;background:#f3f6fa;color:#182b42;margin:0}main{max-width:1120px;margin:auto;padding:28px}section{background:#fff;border:1px solid #d9e0e8;border-radius:12px;padding:24px;margin:18px 0}h1{font-size:36px;margin:0}h2{color:#1b4e82}h3{margin-top:25px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid #e1e6ed;padding:6px;text-align:left;white-space:nowrap}th{background:#e9f0f8}.barrow{display:grid;grid-template-columns:minmax(140px,260px) 1fr 90px;gap:10px;align-items:center;font-size:12px;margin:7px 0}.track{background:#e8eef5;height:13px;border-radius:4px}.fill{background:#2463b5;height:13px;border-radius:4px}svg{max-width:100%;font-size:12px}a{color:#2463b5}small{color:#516477}</style><main><header><small>DATA · F10-T04 · T4 FP32 · síntesis de evidencias</small><h1>Benchmark Lab</h1><p>7 escenarios oficiales, datos auditados. No es una nueva ejecución GPU. Los tiempos corresponden a cada sesión original.</p></header>']
    for i in range(1,8):
        scenario=f'S{i}'; rr=[r for r in rows if r['scenario']==scenario]
        measure={1:'latency',2:'throughput',3:'latency',4:'latency',5:'throughput',6:'training',7:'throughput'}[i]
        subset=[r for r in rr if r['measure']==measure]
        text.append(f'<section><h2>{scenario}</h2>'+bars(subset, f'{measure} ({subset[0]["unit"]})')+table(rr,['case','backend','measure','unit','median','p05','p95','minimum','maximum','source'])+'</section>')
    text.append('<section><h2>Puntos de cruce observados</h2><p>Ratio = latencia referencia / DATA. Mayor que 1 favorece DATA. Se indican intervalos muestreados, no un punto exacto interpolado.</p>')
    for a in c:
        text.append('<h3>'+html.escape(a['phase']+' · '+a['reference']+' vs '+a['data'])+'</h3>'+line_svg([('ratio',a['ratios'])],'Speedup (log)',a['x']+' (log)',True,1.0)+'<p>'+html.escape(a['source']+' · '+a['x']+' · '+str([(x,round(y,4)) for x,y in a['ratios']]))+'</p><p>'+html.escape('Cruces: '+str([(v['lower'],v['upper']) for v in a['brackets']]) if a['brackets'] else 'Sin cruce dentro de tamaños observados.')+'</p>')
    text.append('</section><section><h2>Roofline modelado T4</h2><p>8,1 TFLOP/s FP32; 320 GB/s de referencia; ridge 25,3125 FLOP/byte. '+f'<a href="{SPEC}">Especificaciones NVIDIA</a>.</p><p>Azul: lineales; naranja: atención; verde: decode; violeta: prefill. FLOPs útiles estimados, bytes ideales de payload (no tráfico DRAM medido); el régimen ideal no demuestra el cuello de botella real.</p>'+roof_svg(roof)+table(roof,['label','family','backend','flops','modeled_bytes','arithmetic_intensity','achieved_useful_gflops','modeled_effective_gbs','modeled_roof_fraction','ideal_regime','source'])+'</section>')
    text.append('<section><h2>Nsight Systems (F07-T04)</h2><p>Una solicitud, prefill N64 + 32 decode. Unión de kernels y copias dentro del rango; tiempo descubierto no equivale necesariamente a GPU idle. Bytes CUPTI de copias explícitas, no DRAM.</p>'+table(profile,list(profile[0]))+'<p>'+html.escape(result['profiling_gap'])+'</p></section>')
    for sc in ('unified','scaling','kv-cache','concurrency','atomics'):
        rr=[r for r in rows if r['scenario']==sc]
        text.append('<section><h2>'+html.escape(sc)+'</h2>'+table(rr,['case','backend','measure','unit','median','p05','p95','minimum','maximum','source'])+'</section>')
    history=result['training_history'];text.append('<section><h2>Entrenamiento y validación</h2>'+line_svg([('Train',[(g['step'],g['train_loss']) for g in history]),('Validation',[(g['step'],g['val_loss']) for g in history])],'Loss','Step')+'<p>Mejor checkpoint: '+str(result['training']['best_step'])+'; test perplexity: '+fmt(result['test']['perplexity'])+'.</p></section>')
    text.append('<section><h2>Speedups del scoreboard</h2>'+table(result['speedups'],['scenario','case','backend','reference','speedup','source'])+'</section>')
    text.append('<section><h2>Limitaciones</h2><p>PyTorch eager SDPA math; compiled sin mediciones válidas por error interno LLVM. S2 usa modelos aleatorios y pasos sucesivos, S1 incluye sampling. S3 excluye tokenización y no es TTFT de usuario. S6 HF tiene pretokenización distinta. S7 Torch FIFO no equivale a continuous batching. S2 muestra divergencia natural validada por replay; no se usan tiempos del replay. No confundir sesiones independientes. S4/S6 y throughput S7 incluyen dispersión recalculada desde las rondas medidas; otros campos sin dispersión se dejan vacíos. Cache persistente no equivale a VRAM total.</p></section></main></html>')
    return ''.join(text).encode('utf-8')


def outputs(result,pins):
    return {'metrics.csv':csv_bytes(result['metrics']),'roofline.csv':csv_bytes(result['roofline']),
            'profile.csv':csv_bytes(result['profile']), 'speedups.csv':csv_bytes(result['speedups']), 'training_history.csv':csv_bytes(result['training_history']), 'crossovers.json':canonical(result['crossovers'])+b'\n',
            'summary.json':canonical(result)+b'\n','dashboard.html':render(result),
            'provenance.json':canonical(pins)+b'\n'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);p.add_argument('--verify',action='store_true');a=p.parse_args()
    sources,pins=load(a.root); r=consolidate(sources); files=outputs(r,pins)
    out=a.out or a.root/'docs/results/f10_t04'
    manifest={k:digest(v) for k,v in files.items()};files['manifest.json']=canonical(manifest)+b'\n'
    if a.verify:
        for k,v in files.items():need((out/k).read_bytes().replace(b'\r\n',b'\n')==v,f'non-reproducible output: {k}')
    else:
        out.mkdir(parents=True,exist_ok=True)
        for k,v in files.items():(out/k).write_bytes(v)
    print(f"PASS: 7/7 scenarios; {len(r['metrics'])} metric rows; {len(r['roofline'])} modeled roofline points; {len(r['profile'])} archived profile phases; {len(r['crossovers'])} crossover comparisons")
    print('PASS: deterministic outputs verified' if a.verify else 'PASS: outputs generated')


if __name__=='__main__':main()
