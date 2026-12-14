"""Scaled FP32 math-SDPA worker; per-slot prefill, genuine batched decode."""
import argparse,json,time
from pathlib import Path
import torch
from torch_fp32_reference import TorchCache,configure_torch
from verify_tllm_loader import require

def main():
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--backend',choices=('Torch-CPU','Torch-GPU'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);a=p.parse_args();configure_torch();data=json.loads(a.control.read_text());c=data['control'];cfg=c['config'];n=c['prompt'];b=c['batch'];warm=c['warmup'];runs=c['runs'];dec=c['phase']=='decode';device='cuda' if a.backend=='Torch-GPU' else 'cpu';m=TorchCache(a.weights,cfg,device).eval();cache=m.new_cache(b);size=sum(t.numel()*t.element_size() for layer in cache for t in layer);ids=torch.tensor(data['tokens'],dtype=torch.long);rows=[]
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def host(x):
        require(x.dtype==torch.float32,'FP32');y=x.detach().cpu().contiguous();sync();return y
    def raw(x):return x.numpy().astype('<f4',copy=False).tobytes()
    with torch.inference_mode(),a.capture.open('xb') as f:
        if dec:
            sync();start=time.perf_counter_ns()
            for s in range(b):
                slot=tuple(tuple(t[s:s+1] for t in layer) for layer in cache);f.write(raw(host(m(ids[s:s+1,:n].to(device),slot,0))))
            init=time.perf_counter_ns()-start
        else:init=0
        for r in range(warm+runs):
            sync();start=time.perf_counter_ns();x=host(m(ids[:,n+r:n+r+1].to(device) if dec else ids[:,:n].to(device),cache,n+r if dec else 0));end=time.perf_counter_ns();f.write(raw(x));rows.append(dict(round=r,warmup=int(r<warm),position=n+r+1 if dec else n,elapsed_ns=end-start,cache_bytes=size))
    env=dict(device=device,device_name=torch.cuda.get_device_name() if device=='cuda' else 'CPU',version=torch.__version__,threads=torch.get_num_threads(),precision=torch.get_float32_matmul_precision(),tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,math_sdp=torch.backends.cuda.math_sdp_enabled(),flash_sdp=torch.backends.cuda.flash_sdp_enabled(),mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled())
    a.out.write_text(json.dumps(dict(rows=rows,initial_prefill_ns=init,torch_environment=env)),encoding='utf-8')
if __name__=='__main__':main()
