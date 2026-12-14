"""Independent Torch FP32 cache adapter for exported TLLM layout, using SDPA."""
from pathlib import Path
import torch
import torch.nn.functional as F
from export_inference import layout, header
from verify_tllm_loader import require

class TorchCache(torch.nn.Module):
    def __init__(self, path, cfg, device):
        super().__init__(); self.cfg=cfg; self.device=torch.device(device)
        raw=Path(path).read_bytes(); require(raw[:36]==header(cfg),'TLLM header')
        self.names={}; offset=36
        for i,(name,shape) in enumerate(layout(cfg)):
            count=1
            for n in shape: count*=n
            end=offset+4*count; require(end<=len(raw),'short weights')
            t=torch.frombuffer(bytearray(raw[offset:end]),dtype=torch.float32).reshape(shape).to(self.device)
            require(bool(torch.isfinite(t).all()),'nonfinite weights'); key=f'w{i}'; self.register_buffer(key,t); self.names[name]=key; offset=end
        require(offset==len(raw),'trailing weights')
    def w(self,n): return getattr(self,self.names[n])
    def new_cache(self,batch=1):
        c=self.cfg; d,h,cap,w=c['d_model'],c['n_heads'],c['context'],c['conv_width']
        return tuple((torch.empty((batch,h,cap,d//h),device=self.device,dtype=torch.float32),torch.empty((batch,h,cap,d//h),device=self.device,dtype=torch.float32),torch.zeros((batch,d,w-1),device=self.device,dtype=torch.float32)) for _ in range(c['n_layers']))
    def forward(self,ids,cache,pos=0):
        c=self.cfg; d,h,w,win=c['d_model'],c['n_heads'],c['conv_width'],c['window']; b,n=ids.shape
        x=F.embedding(ids,self.w('tok_emb.weight'))+self.w('pos_emb.weight')[pos:pos+n]
        for i,(kstore,vstore,hist) in enumerate(cache):
            prefix=f'blocks.{i}.'
            def wgt(name):return self.w(prefix+name)
            def norm(x,name):return F.layer_norm(x,(d,),wgt(name+'.weight'),wgt(name+'.bias'),1e-5)
            def lin(x,name):return F.linear(x,wgt(name+'.weight'),wgt(name+'.bias'))
            z=norm(x,'ln1').transpose(1,2)
            inp=torch.cat((hist,z),dim=-1) if pos else F.pad(z,(w-1,0))
            conv=F.conv1d(inp,wgt('conv.weight').unsqueeze(1),wgt('conv.bias'),groups=d).transpose(1,2)
            if w>1:hist.copy_(inp[:,:,-(w-1):])
            x=x+conv
            q,k,v=lin(norm(x,'ln2'),'attn.qkv').chunk(3,dim=-1)
            q,k,v=(a.reshape(b,n,h,d//h).transpose(1,2) for a in (q,k,v))
            kstore[:,:,pos:pos+n,:].copy_(k);vstore[:,:,pos:pos+n,:].copy_(v)
            if pos==0 and win==0:
                a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            else:
                start=max(0,pos-win+1) if win else 0
                keys=kstore[:,:,start:pos+n,:]; vals=vstore[:,:,start:pos+n,:]
                if n==1:a=F.scaled_dot_product_attention(q,keys,vals)
                else:
                    qi=torch.arange(pos,pos+n,device=self.device)[:,None];ki=torch.arange(start,pos+n,device=self.device)[None,:]
                    mask=ki<=qi
                    if win: mask=mask & (ki>qi-win)
                    a=F.scaled_dot_product_attention(q,keys,vals,attn_mask=mask)
            x=x+lin(a.transpose(1,2).reshape(b,n,d),'attn.proj')
            x=x+lin(F.gelu(lin(norm(x,'ln3'),'fc1'),approximate='none'),'fc2')
        return F.linear(F.layer_norm(x[:,-1:,:],(d,),self.w('ln_f.weight'),self.w('ln_f.bias'),1e-5),self.w('tok_emb.weight'))

def configure_torch():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):torch.backends.cuda.enable_cudnn_sdp(False)
