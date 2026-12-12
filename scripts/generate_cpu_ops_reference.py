"""Generate diagnostic first-block fixtures using PyTorch FP32 CPU.
Not used by C++ inference; Windows verification needs only the standard library.
"""
import argparse
import json
import platform
from pathlib import Path
from verify_tllm_loader import ROOT, ARTIFACTS, PIN, file_sha, require

CASES = {
    'trained': [[445], [445,475,98,867,275,328,102,962]],
    'tiny_random': [[0], [3,1023,5,8,11,2,9,4,6,10]],
    'tiny_window8': [[0], [3,1023,5,8,11,2,9,4,6,10]],
}


def generate(artifacts):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    pins = json.loads(PIN.read_text(encoding='utf-8'))['artifact_members_sha256']
    require(file_sha(artifacts/'manifest.json') == pins['manifest.json'], 'manifest hash')
    cases = []
    with torch.inference_mode():
        for name, prompts in CASES.items():
            root = artifacts/name
            for file in ('model.pt','weights.bin'):
                require(file_sha(root/file) == pins[f'{name}/{file}'], f'{name}/{file} hash')
            ckpt = torch.load(root/'model.pt', map_location='cpu', weights_only=True)
            cfg, w = ckpt['config'], ckpt['model']
            require(all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in w.values()), 'weights finite FP32')
            d, h = cfg['d_model'], cfg['n_heads']
            def norm(x, prefix):
                return F.layer_norm(x, (d,), w[prefix+'.weight'], w[prefix+'.bias'], 1e-5)
            def linear(x, prefix):
                return F.linear(x,w[prefix+'.weight'],w[prefix+'.bias'])
            for ids in prompts:
                stages = {}
                def emit(label,x):
                    require(torch.isfinite(x).all(), f'{label} nonfinite')
                    stages[label] = {'shape': list(x.shape), 'values': x.reshape(-1).tolist()}
                    return x
                n = len(ids)
                x = emit('embedding',w['tok_emb.weight'][ids]+w['pos_emb.weight'][:n])
                n1 = emit('ln1',norm(x,'blocks.0.ln1'))
                padded = F.pad(n1.T.unsqueeze(0),(cfg['conv_width']-1,0))
                conv = emit('conv',F.conv1d(padded,w['blocks.0.conv.weight'].unsqueeze(1),w['blocks.0.conv.bias'],groups=d)[0].T)
                x = emit('residual1',x+conv)
                n2 = emit('ln2',norm(x,'blocks.0.ln2'))
                qkv = emit('qkv',linear(n2,'blocks.0.attn.qkv'))
                q,k,v = [t.reshape(n,h,d//h).transpose(0,1) for t in qkv.split(d,dim=-1)]
                pos = torch.arange(n); mask = pos[None,:] <= pos[:,None]
                if cfg['window']:
                    mask &= pos[:,None]-pos[None,:] < cfg['window']
                a = emit('attention',F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(0,1).reshape(n,d))
                p = emit('projection',linear(a,'blocks.0.attn.proj'))
                x = emit('residual2',x+p)
                n3 = emit('ln3',norm(x,'blocks.0.ln3'))
                fc1 = emit('fc1',linear(n3,'blocks.0.fc1'))
                gelu = emit('gelu',F.gelu(fc1,approximate='none'))
                fc2 = emit('fc2',linear(gelu,'blocks.0.fc2'))
                x = emit('residual3',x+fc2)
                nf = emit('diagnostic_final_norm',norm(x,'ln_f'))
                emit('diagnostic_tied_projection',F.linear(nf,w['tok_emb.weight']))
                cases.append({'model':name,'tokens':ids,'stages':stages})
    return {'schema_version':1,'scope':'first transformer block + diagnostic final norm and tied projection, not full inference',
            'torch':torch.__version__,'platform':platform.platform(),'dtype':'float32','threads':1,
            'atol':1e-3,'rtol':1e-4,'input_manifest_sha256':pins['manifest.json'],
            'weights_sha256':{n:pins[f'{n}/weights.bin'] for n in CASES},'cases':cases}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--out',type=Path,default=ROOT/'tests/fixtures/cpu_ops_reference.json');a=p.parse_args()
    require(not a.out.exists(),'refuse to overwrite fixture'); result=generate(a.artifacts)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,separators=(',',':'),allow_nan=False);f.write('\n')
    print('PASS:',len(result['cases']),'reference cases')

if __name__=='__main__':main()
