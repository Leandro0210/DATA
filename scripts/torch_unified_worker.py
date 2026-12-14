"""Isolated PyTorch worker: timings are host-ready, capture one trace per length."""
import argparse, base64, json, time, traceback
from pathlib import Path
import torch
from torch_fp32_reference import TorchCache, configure_torch
from verify_tllm_loader import ARTIFACTS, require, sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--controls',type=Path,required=True);p.add_argument('--backend',choices=('Torch-CPU','Torch-GPU','Torch-compiled'),required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    configure_torch();c=json.loads(a.controls.read_text(encoding='utf-8'));cfg=c['config'];device='cpu' if a.backend=='Torch-CPU' else 'cuda';compiled=a.backend=='Torch-compiled'
    require(device=='cpu' or torch.cuda.is_available(),'CUDA unavailable');m=TorchCache(ARTIFACTS/c['model']/'weights.bin',cfg,device).eval();fn=m
    if compiled:
        require(hasattr(torch,'compile'),'torch.compile unavailable');torch._dynamo.reset();fn=torch.compile(m,mode='reduce-overhead',fullgraph=True,dynamic=True)
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def host(t):
        require(t.dtype==torch.float32,'non-FP32 output');y=t.detach().cpu().contiguous();sync();return y
    def raw(t):return t.numpy().astype('<f4',copy=False).tobytes()
    def graphs():return int(torch._dynamo.utils.counters['stats']['unique_graphs']) if compiled else 0
    rows=[];captures=[];frozen=[];compile_counts=[]
    with torch.inference_mode():
        if not compiled:
            for case in json.loads((ARTIFACTS/c['model']/'incremental_reference.json').read_text(encoding='utf-8'))['cases']:
                cache=m.new_cache(); ids=case['prompt']; y=host(m(torch.tensor([ids],dtype=torch.long,device=device),cache,0));frozen.append(y.flatten().tolist())
                for i,d in enumerate(case['decode']):
                    y=host(m(torch.tensor([[d['input_token']]],dtype=torch.long,device=device),cache,len(ids)+i));frozen.append(y.flatten().tolist())
        for n in c['lengths']:
            cache=m.new_cache();prompt=torch.tensor([c['token_ids'][:n]],dtype=torch.long);decode=[torch.tensor([[t]],dtype=torch.long) for t in c['token_ids'][n:n+c['steps']]];sync();signature=None;warm_graphs=None
            for r in range(c['runs']+c['warmup']):
                sync();t0=time.perf_counter_ns();first=host(fn(prompt.to(device),cache,0));t1=time.perf_counter_ns();outs=[first];t2=time.perf_counter_ns()
                for j,token in enumerate(decode):outs.append(host(fn(token.to(device),cache,n+j)))
                t3=time.perf_counter_ns();data=b''.join(raw(t) for t in outs);h=sha(data)
                if r==0:signature=h;captures.append(data)
                else:require(h==signature,'repeat digest mismatch')
                if r==c['warmup']-1:
                    warm_graphs=graphs()
                    if compiled:require(warm_graphs>0,'compiled graph count not available')
                if r>=c['warmup'] and compiled:require(graphs()==warm_graphs,'new graph compiled in measured round')
                rows.append(dict(prompt=n,round=r,warmup=int(r<c['warmup']),prefill_ns=t1-t0,decode_ns=t3-t2,position=n+c['steps'],cache_bytes=sum(t.numel()*t.element_size() for layer in cache for t in layer),logits_verified=(c['steps']+1)*cfg['vocab_size'],capture_sha256=h))
            compile_counts.append(dict(prompt=n,graphs_after_warmup=warm_graphs,graphs_after_measurement=graphs()));print('PASS:',a.backend,n,flush=True)
    env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=device,device_name=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),matmul_precision=torch.get_float32_matmul_precision(),matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),cudnn_deterministic=bool(torch.backends.cudnn.deterministic),flash_sdp=torch.backends.cuda.flash_sdp_enabled(),mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),math_sdp=torch.backends.cuda.math_sdp_enabled(),compile_mode='reduce-overhead' if compiled else None,compile_counts=compile_counts)
    with a.out.open('x',encoding='utf-8') as f:json.dump(dict(backend=a.backend,environment=env,rows=rows,frozen=frozen,capture=base64.b64encode(b''.join(captures)).decode('ascii')),f,allow_nan=False)
if __name__=='__main__':main()
