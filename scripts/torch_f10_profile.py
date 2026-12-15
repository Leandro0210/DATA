"""FP32 diagnostic timeline; same host-ready logits and forced histories as C++."""
import sys, json
from contextlib import contextmanager
from pathlib import Path
import torch
from torch_fp32_reference import TorchCache, configure_torch
from torch_sampled_worker import pick
from verify_generation import read_merges, encode

@contextmanager
def phase(name, enabled):
    if enabled: torch.cuda.nvtx.range_push(name)
    try: yield
    finally:
        if enabled: torch.cuda.nvtx.range_pop()

def main():
    weights, merges, prompt, batch, capture = sys.argv[1:]
    batch = int(batch); assert batch in (1,16)
    configure_torch()
    cfg = json.loads(Path(weights).with_name('config.json').read_text())
    assert cfg['vocab_size']==1024
    model = TorchCache(weights,cfg,'cuda').eval()
    cache = model.new_cache(batch)
    raw=Path(prompt).read_bytes(); merges=read_merges(Path(merges))
    with torch.inference_mode(), open(capture,'xb') as f:
        for rnd in range(3):
            measured=rnd==2; torch.cuda.synchronize()
            with phase('tokenize',measured): prompts=[encode(raw,merges) for _ in range(batch)]
            n=len(prompts[0]); assert n and n+8<=cfg['context']
            if measured:
                print('prompt',*prompts[0]); print('cache',sum(t.numel()*t.element_size() for layer in cache for t in layer))
            with phase('prefill',measured):
                p=torch.tensor(prompts,dtype=torch.long,device='cuda')
                # Match DATA's per-slot admission, not a batched prefill.
                logits=torch.cat([model(p[s:s+1],tuple(tuple(t[s:s+1] for t in layer) for layer in cache),0) for s in range(batch)],dim=0)
                host=logits.cpu().contiguous(); torch.cuda.synchronize()
            for j in range(9):
                with phase('sample',measured):
                    u=torch.tensor([((37+13*s+17*j)%97+1)/100 for s in range(batch)],dtype=torch.float64,device='cuda')
                    chosen=pick(logits,u).cpu().tolist(); torch.cuda.synchronize()
                if measured:
                    f.write(host.numpy().astype('<f4',copy=False).tobytes()); print('sample',*chosen)
                if j==8: break
                with phase('decode',measured):
                    t=torch.tensor([[(17+31*s+97*j)%1024] for s in range(batch)],dtype=torch.long,device='cuda')
                    logits=model(t,cache,n+j); host=logits.cpu().contiguous(); torch.cuda.synchronize()
    print('PASS: forced-history profile')
if __name__=='__main__': main()
