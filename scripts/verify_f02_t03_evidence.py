import hashlib, json, statistics, math
from pathlib import Path
root=Path('docs/evidence')
meta=json.loads((root/'F02_T03_validation.json').read_text(encoding='utf-8'))
def verify(name,digest):
    raw=Path(name).read_bytes()
    if digest not in (hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()):
        raise RuntimeError('Hash mismatch: '+name)
    print('PASS:',name)
for key in ('expected_source_sha256_lf','original_evidence_sha256'):
    for name,digest in meta[key].items(): verify(name,digest)
for name,runs,warm in [('F02_T03_colab_benchmark.json',10,1),('F02_T03_colab/smoke_real.json',1,0)]:
    b=json.loads((root/name).read_text(encoding='utf-8'))
    assert b['runs']==runs and b['warmup_per_configuration']==warm
    assert set(b['samples'])=={'cpu_seq','cpu_mt_1','cpu_mt_2','cuda_naive'}
    for backend,samples in b['samples'].items():
        assert len(samples)==runs and len(b['warmups'][backend])==warm
        for s in samples+b['warmups'][backend]:
            assert (s['documents'],s['vocab_size'],s['merges'],s['input_tokens'],s['output_tokens'],s['merge_sha256'])==(64,1024,768,2575039,872312,b['merge_sha256'])
        for field,st in b['statistics'][backend].items():
            vals=[s[field] for s in samples]
            for key,val in [('median',statistics.median(vals)),('min',min(vals)),('max',max(vals)),('stdev',statistics.stdev(vals) if len(vals)>1 else 0)]:
                assert math.isclose(st[key],val,rel_tol=1e-12,abs_tol=1e-12)
    print('PASS: '+name)
print('F02-T03 validation complete')
