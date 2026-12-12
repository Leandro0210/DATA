"""Verify frozen cached inference evidence, without PyTorch or recompilation."""
import json
import math
import platform
from verify_cpu_cache import ROOT, ARTIFACTS, PIN, MODELS, SOURCES, ATOL, RTOL, inputs, argmax, file_sha, sha, require


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def lf_sha(p):
    return sha(p.read_bytes().replace(b'\r\n', b'\n'))


def metric(m, n, ref=None):
    require(m['values']==n, 'logit count')
    e,r,f=(m[k] for k in ('max_abs','rmse','max_tolerance_fraction'))
    require(all(math.isfinite(x) and x>=0 for x in (e,r,f)), 'invalid metric')
    require(e/math.sqrt(n)<=r+1e-14 and r<=e+1e-14, 'RMSE bounds')
    require(f<=1 and f<=e/ATOL+1e-12, 'tolerance')
    if ref is not None:
        require(len(ref)==n and all(math.isfinite(x) for x in ref), 'invalid reference')
        require(e/(ATOL+RTOL*max(map(abs,ref)))<=f+1e-12, 'tolerance lower bound')


def expected():
    vectors,greedy,models=[],[],[]
    manifest=read(ARTIFACTS/'manifest.json')
    for name in MODELS:
        folder=ARTIFACTS/name
        cfg=manifest['models'][name]['config']
        inc=read(folder/'incremental_reference.json'); official=read(folder/'reference.json')
        require(inc['config']==official['config']==cfg, 'config mismatch')
        require((inc['atol'],inc['rtol'],inc['dtype'])==(ATOL,RTOL,'float32'),'reference policy')
        v,ctx=cfg['vocab_size'],cfg['context']
        kv=8*cfg['n_layers']*cfg['d_model']*ctx
        conv=4*cfg['n_layers']*cfg['d_model']*(cfg['conv_width']-1)
        models.append(dict(model=name,cache_bytes=kv+conv,kv_bytes=kv,conv_bytes=conv,invalid_cli_rejected=6))
        for i,c in enumerate(inc['cases']):
            p=len(c['prompt'])
            vectors.append((name,i,'prefill',p,v,c['prefill_logits']))
            for j,d in enumerate(c['decode'],1):
                require(d['cache_position']==p+j,'decode position')
                vectors.append((name,i,'decode',p+j,v,d['logits']))
        entries=[('official',i,e['prompt'],e['greedy']) for i,e in enumerate(official['entries'])]
        if name=='trained':
            g=read(folder/'generation.json'); entries.append(('football_prompt',0,g['prompt_ids'],g['generated_ids']))
        for family,i,prompt,ids in entries:
            require(len(ids)==min(50,ctx-len(prompt)+1) and all(type(t)==int and 0<=t<v for t in ids),'greedy reference')
            greedy.append(dict(model=name,family=family,case=i,prompt_length=len(prompt),generated_ids=ids,position=len(prompt)+len(ids)-1,exact=True))
    return vectors,greedy,models


def verify_report(r, hashes, expected_data):
    vectors,greedy,models=expected_data
    require(r['schema_version']==1 and (r['atol'],r['rtol'])==(ATOL,RTOL),'schema/tolerance')
    require(r['artifact_sha256']==hashes, 'artifact hashes')
    require(r['greedy']==greedy and r['models']==models,'greedy sequences or cache metadata mismatch')
    require(len(r['vectors'])==len(vectors)==49,'vector count')
    for c,(name,i,phase,pos,v,ref) in zip(r['vectors'],vectors):
        require((c['model'],c['case'],c['phase'],c['position'])==(name,i,phase,pos),'vector identity')
        require(c['argmax']==c['reference_argmax']==argmax(ref),'argmax')
        metric(c['pytorch'],v,ref); metric(c['stateless'],v)
        require(c['stateless']['max_abs']==c['stateless']['rmse']==c['stateless']['max_tolerance_fraction']==0,'reported stateless equality')
    require(r['prefill_vectors']==sum(c['phase']=='prefill' for c in r['vectors'])==14,'prefill count')
    require(r['decode_vectors']==sum(c['phase']=='decode' for c in r['vectors'])==35,'decode count')
    require(r['values_verified']==sum(c['pytorch']['values'] for c in r['vectors'])==50176,'total logits')
    require(r['greedy_sequences']==len(greedy)==16 and r['greedy_tokens']==sum(len(c['generated_ids']) for c in greedy)==371,'greedy totals')
    for k,f,m in [('max_abs_pytorch','pytorch','max_abs'),('max_abs_stateless','stateless','max_abs'),('max_tolerance_fraction','pytorch','max_tolerance_fraction')]:
        require(r[k]==max(c[f][m] for c in r['vectors']),'global '+k)


def main():
    e=ROOT/'docs/evidence'; meta=read(e/'F04_T04_validation.json')
    w=read(e/'F04_T04_cache_windows.json'); l=read(e/'F04_T04_cache_linux.json')
    require(w==meta['windows_report'],'Windows report differs from captured terminal')
    require(lf_sha(e/'F04_T04_cache_linux.json')==meta['linux_report_sha256_lf'],'Linux evidence digest')
    require(w['source_sha256_lf']==l['source_sha256_lf'] and set(w['source_sha256_lf'])==set(SOURCES),'source set/hash mismatch')
    for n,h in w['source_sha256_lf'].items():
        require(lf_sha(ROOT/n)==h,'source hash '+n); print('PASS: source',n)
    hashes=inputs(ARTIFACTS); name='trained/generation.json'
    hashes[name]=file_sha(ARTIFACTS/name)
    require(hashes[name]==read(PIN)['artifact_members_sha256'][name],'generation hash')
    exp=expected()
    for label,r in [('Windows',w),('Linux',l)]:
        verify_report(r,hashes,exp)
        print(f'PASS: {label}: 49 vectors, 50176 logits, 371 greedy tokens, max abs={r["max_abs_pytorch"]:.9g}, stateless exact')
    p=meta['end_to_end_windows_reported']; g=read(ARTIFACTS/name)
    require(p['prompt']==g['prompt'] and p['text']==g['prompt']+g['continuation_utf8_replacement'],'end-to-end text')
    require(p['input_tokens']==len(g['prompt_ids'])==8 and p['generated_tokens']==len(g['generated_ids'])==50,'end-to-end token counts')
    require(p['position']==p['input_tokens']+p['generated_tokens']-1==57 and p['cache_bytes']==w['models'][0]['cache_bytes']==3164160,'end-to-end state')
    if platform.system()=='Windows':
        require(file_sha(ROOT/'models/bpe/cpu_seq/merges.tsv')==p['merges_sha256'],'tokenizer hash')
        for exe,key in [('data_cpu_cache_cli.exe','executable_sha256'),('data_cpu_transformer_cli.exe','stateless_executable_sha256')]:
            require(file_sha(ROOT/'build'/exe)==w[key],'original Windows executable changed: '+exe)
        print('PASS: original Windows executable hashes and tokenizer')
    else:
        print('NOTE: Windows executables and local tokenizer not checked on this host')
    print('PASS: captured end-to-end text and state match frozen reference')
    print('F04-T04 validation complete')


if __name__=='__main__':
    main()
