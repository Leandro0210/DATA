"""Verify end-to-end generation; raw logits and byte output archived in JSON."""
import argparse
import json
import math
import platform
import subprocess
import tempfile
from pathlib import Path
from verify_sampling import ROOT, ARTIFACTS, probabilities, uniforms, select, inputs, require, file_sha
from verify_tllm_loader import PIN, sha

MERGES=ROOT/'models/bpe/cpu_seq/merges.tsv'
MERGES_SHA='06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10'
CPU=('cpu-seq','cpu-mt')
GPU=CPU+('cuda-naive','cuda-opt')
SOURCES=('CMakeLists.txt','include/data/generation.hpp','src/inference/generation.cpp','src/inference/generate_cli.cpp','tests/unit/test_generation.cpp','scripts/verify_generation.py','scripts/generate_text.py','tests/unit/test_generation_reference.py')

def read_merges(path):
    rows=path.read_text(encoding='ascii').splitlines()
    require(rows[0]=='id\tleft\tright\tcount','BPE header')
    out=[];seen=set()
    for row in rows[1:]:
        i,a,b,c=map(int,row.split('\t'))
        require(i==256+len(out) and 0<=a<i and 0<=b<i and c>0 and (a,b) not in seen,'invalid BPE row')
        seen.add((a,b));out.append((a,b,i))
    require(len(out)==768,'BPE vocab')
    return out

def encode(raw,merges):
    ids=list(raw)
    for a,b,t in merges:
        res=[];i=0
        while i<len(ids):
            if i+1<len(ids) and ids[i]==a and ids[i+1]==b:res.append(t);i+=2
            else:res.append(ids[i]);i+=1
        ids=res
    return ids

def expansions(merges):
    out=[bytes([i]) for i in range(256)]
    for a,b,_ in merges:
        require(len(out[a])+len(out[b])<=1048576,'expansion limit')
        out.append(out[a]+out[b])
    return out

def decode(ids,exp):
    require(all(type(t) is int and 0<=t<len(exp) for t in ids),'token range')
    return b''.join(exp[t] for t in ids)

def args(exe,weights,merges,backend,prompt,count,mode):
    t,k,p=mode
    return [str(exe),'--weights',str(weights),'--merges',str(merges),'--backend',backend,'--prompt-hex',prompt.hex(),'--max-new-tokens',str(count),'--temperature',str(t),'--top-k',str(k),'--top-p',str(p),'--seed','1337','--workers','2','--trace','1']

def invoke(cmd):
    p=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=300)
    return json.loads(p.stdout)

def audit(row,case,backend,merges,exp):
    name,model,raw,count,mode,context,cache=case
    ids=encode(raw,merges);require(ids and len(ids)<=context,'reference prompt context')
    n=min(count,context-len(ids)+1);t,k,p=mode
    require(set(row)=={'backend','prompt_hex','prompt_ids','generated_ids','continuation_hex','position','stop_reason','cache_bytes','workspace_bytes','logits'},'schema')
    require(row['backend']==backend and row['prompt_hex']==raw.hex() and row['prompt_ids']==ids and decode(ids,exp)==raw,'prompt encoding')
    require(len(row['generated_ids'])==len(row['logits'])==n and row['position']==(len(ids)+n-1 if n else 0),'length/position')
    require(row['stop_reason']==('context_limit' if n<count else 'max_new_tokens'),'stop reason')
    require(row['cache_bytes']==cache and ((row['workspace_bytes']>0)==(backend=='cuda-opt')),'memory metadata')
    require(decode(row['generated_ids'],exp).hex()==row['continuation_hex'],'decoded bytes')
    us=list(uniforms(1337,n))
    for i,(logits,token) in enumerate(zip(row['logits'],row['generated_ids'])):
        require(len(logits)==1024 and all(math.isfinite(v) for v in logits),'finite logits')
        d=probabilities(logits,t,k,p);expected=d[0][0] if t==0 else select(d,us[i]);require(token==expected,'sampling mismatch')
    return n

def cases(artifacts,merges,synthetic=False):
    g=json.loads((artifacts/'trained/generation.json').read_text(encoding='utf-8'))
    raw=g['prompt'].encode();other='Fútbol\nBolivia 🇧🇴'.encode();greedy=(0.,0,1.);random=(.8,40,.9)
    model='tiny_random' if synthetic else 'trained';ctx=32 if synthetic else 256;cache=17152 if synthetic else 3164160
    # Use short inputs for local synthetic vocabulary; never label them trained-BPE results.
    if synthetic:raw=b'ab';other='Fútbol'.encode()
    b=next(i for i in range(256) if len(encode(bytes([i])*32,merges))==32)
    full=bytes([b])*32
    return [('football_greedy',model,raw,8 if synthetic else 50,greedy,ctx,cache),('unicode_greedy',model,other,8,greedy,ctx,cache),('football_sampling',model,raw,12,random,ctx,cache),('unicode_sampling',model,other,8,(1.,0,.9),ctx,cache),('zero','tiny_random',b'a',0,greedy,32,17152),('full_context','tiny_random',full,4,greedy,32,17152),('clipped','tiny_window8',full[:-1],5,random,32,17152)]

def verify(artifacts,build,merges_path,backends,synthetic=False):
    pins=inputs(artifacts);gpath=artifacts/'trained/generation.json';pins['trained/generation.json']=file_sha(gpath)
    require(pins['trained/generation.json']==json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']['trained/generation.json'],'generation pin')
    mh=file_sha(merges_path);require(synthetic or mh==MERGES_SHA,'real tokenizer hash mismatch')
    merges=read_merges(merges_path);exp=expansions(merges)
    exe=build/('data_generate.exe' if platform.system()=='Windows' else 'data_generate')
    rows=[];total=0;maxerr=0.;comparisons=0;g=json.loads(gpath.read_text(encoding='utf-8'))
    for case in cases(artifacts,merges,synthetic):
        name,model,raw,count,mode,ctx,cache=case;reference=None
        for backend in backends:
            cmd=args(exe,artifacts/model/'weights.bin',merges_path,backend,raw,count,mode)
            result=invoke(cmd);n=audit(result,case,backend,merges,exp);require(invoke(cmd)==result,'same seed repeat differs')
            if not synthetic and name=='football_greedy':
                require(result['prompt_ids']==g['prompt_ids'] and result['generated_ids']==g['generated_ids'] and result['continuation_hex']==g['continuation_hex'],'frozen football reference mismatch')
            if reference is None:reference=result
            else:
                if mode[0]==0:require(result['generated_ids']==reference['generated_ids'],'greedy backend mismatch')
                # Compare only logits on a common autoregressive prefix; stop at first differing sample.
                for i,(xs,ys) in enumerate(zip(result['logits'],reference['logits'])):
                    for x,y in zip(xs,ys):
                        err=abs(x-y);require(err<=.001+.0001*abs(y),'backend logit mismatch');maxerr=max(maxerr,err);comparisons+=1
                    if result['generated_ids'][i]!=reference['generated_ids'][i]:break
            total+=n;rows.append({'case':name,'model':model,'mode':list(mode),'count':count,'result':result})
            print(f'PASS: {name} {backend}: {n} generated, repeated exactly',flush=True)
    # Invalid inputs, all must fail without JSON output; CPU-only CUDA also rejected.
    base=args(exe,artifacts/'tiny_random/weights.bin',merges_path,'cpu-seq',b'a',1,(0.,0,1.))
    bad=[('--prompt-hex',''),('--prompt-hex','abc'),('--prompt-hex','zz'),('--prompt-hex',(b'x'*4096).hex()),('--temperature','nan'),('--temperature','-1'),('--top-k','1025'),('--top-p','0'),('--seed','-1'),('--max-new-tokens','-1'),('--workers','0'),('--trace','2'),('--backend','bad')]
    # Use a guaranteed over-context input rather than assumptions about BPE compression.
    full=cases(artifacts,merges,synthetic)[5][2];bad[3]=('--prompt-hex',(full+full[:1]).hex())
    if backends==CPU:bad.append(('--backend','cuda-opt'))
    for key,value in bad:
        cmd=base.copy();cmd[cmd.index(key)+1]=value;p=subprocess.run(cmd,capture_output=True,text=True,timeout=60);require(p.returncode!=0 and not p.stdout.strip(),'invalid accepted '+key)
    return {'schema_version':1,'task':'F08-T02','synthetic_tokenizer':synthetic,'platform':platform.platform(),'backends':list(backends),'merges_sha256':mh,'artifact_sha256':pins,'source_sha256_lf':{n:sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n')) for n in SOURCES},'executable_sha256':file_sha(exe),'configurations':len(rows),'generated_ids':total,'captured_logits':total*1024,'compared_logits':comparisons,'max_abs':maxerr,'invalid_cli_rejected':len(bad),'rows':rows}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--artifacts',type=Path,default=ARTIFACTS);p.add_argument('--merges',type=Path,default=MERGES);p.add_argument('--cuda',action='store_true');p.add_argument('--synthetic',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'report exists');r=verify(a.artifacts.resolve(),a.build_dir.resolve(),a.merges.resolve(),GPU if a.cuda else CPU,a.synthetic);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,allow_nan=False,separators=(',',':'));f.write('\n')
    print(f'PASS: {r["configurations"]} configurations, {r["generated_ids"]} sampled IDs, {r["captured_logits"]} captured logits, {r["compared_logits"]} cross-backend comparisons, {r["invalid_cli_rejected"]} invalid cases; max abs={r["max_abs"]:.9g}')
if __name__=='__main__':main()
