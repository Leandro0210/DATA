"""Optional independent PyTorch CPU check of every logit at maximum context."""
import argparse
import json
import platform
from pathlib import Path
import torch
import torch.nn.functional as F
from verify_cpu_transformer import MODELS, ATOL, RTOL, inputs, run, ROOT, ARTIFACTS
from verify_tllm_loader import PIN, file_sha, require
from verify_cpu_ops import compare


def independent_forward(s, c, ids):
    d,h,w,window=(c[k] for k in ('d_model','n_heads','conv_width','window'))
    n=len(ids)
    x=s['tok_emb.weight'][torch.tensor(ids)].unsqueeze(0)+s['pos_emb.weight'][:n]
    for i in range(c['n_layers']):
        prefix=f'blocks.{i}.'
        def norm(a,key):
            return F.layer_norm(a,(d,),s[prefix+key+'.weight'],s[prefix+key+'.bias'],1e-5)
        def linear(a,key):
            return F.linear(a,s[prefix+key+'.weight'],s[prefix+key+'.bias'])
        z=norm(x,'ln1').transpose(1,2)
        x=x+F.conv1d(F.pad(z,(w-1,0)),s[prefix+'conv.weight'].unsqueeze(1),s[prefix+'conv.bias'],groups=d).transpose(1,2)
        q,k,v=(a.reshape(1,n,h,d//h).transpose(1,2) for a in linear(norm(x,'ln2'),'attn.qkv').chunk(3,-1))
        pos=torch.arange(n); delta=pos[:,None]-pos[None,:];mask=delta>=0
        if window:mask &= delta<window
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(1,n,d)
        x=x+linear(a,'attn.proj')
        x=x+linear(F.gelu(linear(norm(x,'ln3'),'fc1')),'fc2')
    return F.linear(F.layer_norm(x,(d,),s['ln_f.weight'],s['ln_f.bias'],1e-5),s['tok_emb.weight'])[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--exe',type=Path,default=ROOT/'build/data_cpu_transformer_cli')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();require(not a.out.exists(),'output already exists')
    hashes=inputs(a.artifacts); pins=json.loads(PIN.read_text())['artifact_members_sha256']
    torch.set_num_threads(2); results=[]
    with torch.no_grad():
        for name in MODELS:
            root=a.artifacts/name;key=f'{name}/model.pt';hashes[key]=file_sha(root/'model.pt')
            require(hashes[key]==pins[key],'frozen PyTorch model hash')
            z=torch.load(root/'model.pt',map_location='cpu',weights_only=True);c=z['config']
            ref=json.loads((root/'reference.json').read_text());require(c==ref['config'],'config mismatch')
            ids=next(e['prompt'] for e in ref['entries'] if len(e['prompt'])==c['context'])
            require(all(t.dtype==torch.float32 for t in z['model'].values()),'not FP32')
            y=independent_forward(z['model'],c,ids)
            actual=run(a.exe.resolve(),root/'weights.bin','forward',ids,c['vocab_size'])
            m=compare(actual,{'shape':list(y.shape),'values':y.flatten().tolist()},ATOL,RTOL)
            results.append({'model':name,'shape':list(y.shape),**m})
            print(f'PASS: {name} {list(y.shape)} {m}')
    report={'schema_version':1,'platform':platform.platform(),'torch':torch.__version__,'threads':2,
            'executable_sha256':file_sha(a.exe),'script_sha256':file_sha(Path(__file__)),
            'artifact_sha256':hashes,'atol':ATOL,'rtol':RTOL,'cases':results,
            'values_verified':sum(x['values'] for x in results),'max_abs':max(x['max_abs'] for x in results)}
    with a.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')

if __name__=='__main__':main()
