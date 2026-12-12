import torch, pathlib,json,math
import torch.nn.functional as F
import argparse
parser=argparse.ArgumentParser(description='Independent FP32 full-forward logit check; requires PyTorch')
parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('artifacts/inference/f03_base_v1'))
root=parser.parse_args().artifacts; torch.set_num_threads(2)
for p in root.iterdir():
 if not p.is_dir():continue
 z=torch.load(p/'model.pt',weights_only=True,map_location='cpu'); s=z['model']; c=z['config']; D=c['d_model']; H=c['n_heads']; W=c['conv_width']; V=c['window']
 def forward(ids):
  x=s['tok_emb.weight'][torch.tensor(ids)].unsqueeze(0)+s['pos_emb.weight'][:len(ids)]
  for i in range(c['n_layers']):
   b=f'blocks.{i}.'
   def ln(x,n):return F.layer_norm(x,(D,),s[b+n+'.weight'],s[b+n+'.bias'],1e-5)
   def lin(x,n):return F.linear(x,s[b+n+'.weight'],s[b+n+'.bias'])
   x=x+F.conv1d(F.pad(ln(x,'ln1').transpose(1,2),(W-1,0)),s[b+'conv.weight'].unsqueeze(1),s[b+'conv.bias'],groups=D).transpose(1,2)
   q,k,v=(t.reshape(1,len(ids),H,D//H).transpose(1,2) for t in lin(ln(x,'ln2'),'attn.qkv').chunk(3,-1)); pos=torch.arange(len(ids)); delta=pos[:,None]-pos[None,:]; mask=delta>=0
   if V:mask &= delta<V
   a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(1,len(ids),D)
   x=x+lin(a,'attn.proj'); x=x+lin(F.gelu(lin(ln(x,'ln3'),'fc1')),'fc2')
  return (F.layer_norm(x,(D,),s['ln_f.weight'],s['ln_f.bias'],1e-5)@s['tok_emb.weight'].T)[0,-1]
 errs=[]; ref=json.loads((p/'reference.json').read_text()); inc=json.loads((p/'incremental_reference.json').read_text())
 def compare(ids,v):
  a=forward(ids); b=torch.tensor(v); assert torch.allclose(a,b,atol=1e-3,rtol=1e-4); errs.append(float((a-b).abs().max()))
 with torch.no_grad():
  for e in ref['entries']:compare(e['prompt'],e['last_logits'])
  for e in inc['cases']:
   ids=e['prompt'][:];compare(ids,e['prefill_logits'])
   for t in e['decode']:ids.append(t['input_token']);compare(ids,t['logits'])
 print(p.name,len(errs),max(errs))
