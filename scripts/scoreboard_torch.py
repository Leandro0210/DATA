"""PyTorch math-SDPA attention and single-owner FIFO generation baseline."""
import argparse, json, time, struct, hashlib, statistics, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
from torch_fp32_reference import TorchCache, configure_torch
from verify_generation import ARTIFACTS, read_merges, encode, expansions, decode
from verify_sampling import uniforms
from benchmark_concurrent import CASES, REQUESTS


def attention(n,d,h,w,rounds,device,capture):
    state=1337;values=[]
    for _ in range(n*3*d):
        state=(1664525*state+1013904223)&0xffffffff;values.append(((state>>16)-32768)/32768)
    x=torch.tensor(values,dtype=torch.float32,device=device).reshape(n,3*d)
    q,k,v=[t.reshape(n,h,d//h).transpose(0,1).unsqueeze(0) for t in x.chunk(3,dim=-1)]
    mask=None
    if w:
        i=torch.arange(n,device=device);mask=(i[:,None]>=i[None,:]) & (i[:,None]-i[None,:]<w)
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    times=[];first=None
    with torch.inference_mode():
        for _ in range(rounds):
            sync();start=time.perf_counter_ns();y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=not w).transpose(1,2).reshape(n,d);sync();times.append(time.perf_counter_ns()-start)
            raw=y.cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()
            if first is None:first=raw;capture.write_bytes(raw)
            elif raw!=first:raise ValueError('attention repeat mismatch')
    return times


def sample(x, mode, u):
    t,k,p=mode;x=x.reshape(-1)
    if not t:return x.argmax()
    z,order=torch.sort(x.double(),descending=True,stable=True)
    if k:z,order=z[:k],order[:k]
    mass=torch.exp((z-z[0])/t);cum=mass.cumsum(0)
    keep=(cum-mass)<p*mass.sum() if p<1 else torch.ones_like(mass,dtype=torch.bool)
    mass=mass*keep;cum=mass.cumsum(0);idx=(cum<=u*mass.sum()).sum().clamp(max=len(z)-1)
    return order.gather(0,idx.reshape(1))[0]


def serving(merges_path,device,clients,warm,runs,model='trained'):
    merges=read_merges(merges_path);exp=expansions(merges);cfg=json.loads((ARTIFACTS/model/'config.json').read_text());clock=time.perf_counter_ns
    # Single owner creates and destroys model/cache; one pending request per producer.
    holder={}
    def initialize():
        holder['model']=TorchCache(ARTIFACTS/model/'weights.bin',cfg,device).eval();holder['cache']=holder['model'].new_cache()
        if device=='cuda':torch.cuda.synchronize()
    def infer(case,submitted,trace=False):
        begin=clock();prompt,count,mode,seed=CASES[case];raw=prompt.encode('utf-8');ids=encode(raw,merges);n=min(count,cfg['context']-len(ids)+1)
        assert n>0 and ids
        generated=[];gaps=[];logits=[];last=None;m=holder['model'];cache=holder['cache']
        with torch.inference_mode():
            x=m(torch.tensor([ids],device=device,dtype=torch.long),cache,0)
            for j,u in enumerate(uniforms(seed,n)):
                if trace:logits.append(x.detach().cpu().reshape(-1).tolist())
                t=sample(x,mode,u);generated.append(int(t.item()));stamp=clock()
                if j==0:ttft=stamp-submitted
                else:gaps.append(stamp-last)
                last=stamp
                if j+1<n:x=m(t.reshape(1,1),cache,len(ids)+j)
        result=dict(prompt_ids=ids,generated_ids=generated,continuation_hex=decode(generated,exp).hex(),position=len(ids)+n-1,stop_reason='context_limit' if n<count else 'max_new_tokens',queue_ns=begin-submitted,service_ns=clock()-begin,ttft_ns=ttft,itl_ns=gaps)
        if trace:result.update(backend='torch-'+device,prompt_hex=raw.hex(),logits=logits)
        return result
    rounds=[]
    with ThreadPoolExecutor(max_workers=1) as owner:
        owner.submit(initialize).result();baseline=[owner.submit(infer,i,clock(),True).result() for i in range(3)]
        for r in range(warm+runs):
            ready=threading.Barrier(clients+1);go=threading.Event()
            def client(i):
                ready.wait();go.wait();rows=[]
                for j in range(REQUESTS):
                    c=(i+j)%3;t=clock();x=owner.submit(infer,c,t).result();x.update(client=i,request=j,case=c,client_ns=clock()-t);rows.append(x)
                return rows
            with ThreadPoolExecutor(max_workers=clients) as producers:
                fs=[producers.submit(client,i) for i in range(clients)];ready.wait();start=clock();go.set();rows=[x for f in fs for x in f.result()];elapsed=clock()-start
            rounds.append(dict(round=r,warmup=r<warm,elapsed_ns=elapsed,rows=rows))
        owner.submit(holder.clear).result()
    return dict(backend='torch-'+device,clients=clients,warmup=warm,runs=runs,baseline=baseline,rounds=rounds,version=str(torch.__version__))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('attention','serving'));p.add_argument('--device',choices=('cpu','cuda'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--capture',type=Path);p.add_argument('--n',type=int,default=8);p.add_argument('--d',type=int,default=256);p.add_argument('--heads',type=int,default=4);p.add_argument('--window',type=int,default=0);p.add_argument('--rounds',type=int,default=3);p.add_argument('--merges',type=Path);p.add_argument('--clients',type=int,default=16);p.add_argument('--warmup',type=int,default=2);p.add_argument('--runs',type=int,default=10);a=p.parse_args();configure_torch()
    if a.mode=='attention':result=dict(times=attention(a.n,a.d,a.heads,a.window,a.rounds,a.device,a.capture),torch_version=str(torch.__version__))
    else:result=serving(a.merges,a.device,a.clients,a.warmup,a.runs)
    a.out.write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
