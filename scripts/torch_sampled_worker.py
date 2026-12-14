"""PyTorch FP64 stable top-p sampling on the same device as FP32 inference."""
import json,sys,time
from pathlib import Path
import torch
from torch_fp32_reference import TorchCache,configure_torch

def pick(logits,u):
    z,order=torch.sort(logits.reshape(len(u),-1).double(),dim=-1,descending=True,stable=True)
    mass=torch.exp(z-z[:,:1]);cum=mass.cumsum(-1);keep=(cum-mass)<(.9*mass.sum(-1,keepdim=True));mass=mass*keep
    cum=mass.cumsum(-1);target=u[:,None]*mass.sum(-1,keepdim=True);idx=(cum<=target).sum(-1).clamp(max=logits.shape[-1]-1)
    return order.gather(1,idx[:,None]).flatten()

def main():
    ctl,w,label,cap,out=map(str,sys.argv[1:]);d=json.loads(Path(ctl).read_text());c=d['case'];ctrl=d['control'];configure_torch();device='cuda' if label=='Torch-GPU' else 'cpu';b=c['batch'];rows=[];next_ids=[];next_device=None
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def host(x):return x.detach().cpu().contiguous()
    def capture(f,x):f.write(host(x).numpy().astype('<f4',copy=False).tobytes())
    def u(x):return torch.tensor(x,device=device,dtype=torch.float64)
    if c['kind']=='decode':m=TorchCache(w,c['config'],device).eval();cache=m.new_cache(b);prompt=torch.tensor(ctrl['prompts'],device=device,dtype=torch.long);n=prompt.shape[1]
    else:m=None
    with torch.inference_mode(),open(cap,'wb') as f:
        for i,k in enumerate(ctrl['rounds']):
            if k['initial']:
                # Match DATA's per-slot prefill; avoid a B16 full-attention prefill allocation.
                first=torch.cat([m(prompt[s:s+1],tuple(tuple(t[s:s+1] for t in layer) for layer in cache),0) for s in range(b)],dim=0)
                next_device=pick(first,u(k['initial']));next_ids=host(next_device).tolist();capture(f,first)
            uniform=u(k['uniform']);inputs=next_ids if m else [];x=torch.tensor(k['logits'],device=device,dtype=torch.float32) if not m else None
            pos=n if m and c['policy']=='exact' else n+i if m else 0
            sync();start=time.perf_counter_ns()
            if m:x=m(next_device[:,None],cache,pos)
            chosen=pick(x,uniform);h=host(x);ids=host(chosen).tolist();sync();ns=time.perf_counter_ns()-start
            capture(f,h);rows.append(dict(round=i,warmup=int(i<c['warmup']),context=pos+1 if m else 0,elapsed_ns=ns,cache_bytes=sum(t.numel()*t.element_size() for layer in cache for t in layer) if m else 0,input_ids=inputs,sampled_ids=ids));next_ids=ids;next_device=chosen
    env=dict(device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',version=str(torch.__version__),threads=torch.get_num_threads(),precision=torch.get_float32_matmul_precision(),tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,math_sdp=torch.backends.cuda.math_sdp_enabled(),flash_sdp=torch.backends.cuda.flash_sdp_enabled(),mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled())
    Path(out).write_text(json.dumps(dict(rows=rows,torch_environment=env)),encoding='utf-8')
if __name__=='__main__':main()
