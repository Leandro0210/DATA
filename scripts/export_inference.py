"""F03-T03: use the pinned course exporter; audit weights and FP32 numerical references."""
import argparse, csv, hashlib, json, math, os, shutil, struct, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'reference/upstream/final_project/reference'
DATA=ROOT/'data/processed/football_small_v1_tokens'
CKPT=ROOT/'artifacts/training/f03_base_v1/best.pt'
OUT=ROOT/'artifacts/inference/f03_base_v1'
CKPT_SHA='c7ed7cbfe363f8e5a400a0ece104261a1884218fa84ccc4b286c51d8f32b05e3'
WEIGHTS_SHA='01bf50b1e6af6ef517625fe23d6f5b98406fa9db920557b16b8f3d4984b40b3a'
DATA_SHA='b5c911a380ea025f293f75b9eadb12233c0fd2de8e57c1debab8e0e539ab4236'
KEYS=('vocab_size','d_model','n_layers','n_heads','context','conv_width','window')
BASE=dict(zip(KEYS,(1024,256,6,4,256,4,0)))
REF_BLOBS={'model.py':'b6cb3c99684cc3a0dd9edf8de2d72ffad88b2115','export.py':'a8df83dadd9d1e0acd534706ad283a4d3483ec2f'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha(p.read_bytes())
def json_write(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def check_refs():
    for name,expected in REF_BLOBS.items():
        b=(REF/name).read_bytes()
        require(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected,'official blob mismatch: '+name)

def layout(cfg):
    require(set(cfg)==set(KEYS) and all(type(cfg[k]) is int for k in KEYS),'invalid config')
    v,d,l,h,c,w,win=(cfg[k] for k in KEYS)
    require(min(v,d,l,h,c,w)>0 and d%h==0 and 0<=win<=c,'invalid dimensions')
    yield 'tok_emb.weight',(v,d)
    yield 'pos_emb.weight',(c,d)
    for i in range(l):
        prefix=f'blocks.{i}.'
        for n,s in [('ln1.weight',(d,)),('ln1.bias',(d,)),('conv.weight',(d,w)),('conv.bias',(d,)),('ln2.weight',(d,)),('ln2.bias',(d,)),('attn.qkv.weight',(3*d,d)),('attn.qkv.bias',(3*d,)),('attn.proj.weight',(d,d)),('attn.proj.bias',(d,)),('ln3.weight',(d,)),('ln3.bias',(d,)),('fc1.weight',(4*d,d)),('fc1.bias',(4*d,)),('fc2.weight',(d,4*d)),('fc2.bias',(d,))]: yield prefix+n,s
    yield 'ln_f.weight',(d,)
    yield 'ln_f.bias',(d,)

def header(cfg):
    list(layout(cfg)); return struct.pack('<4sI7i',b'TLLM',1,*(cfg[k] for k in KEYS))

def audit_weights(path,cfg,state):
    import torch
    entries=[]; offset=36; params=0
    spec=list(layout(cfg)); require(set(state)=={n for n,_ in spec},'unexpected state keys')
    with path.open('rb') as f:
        require(f.read(36)==header(cfg),'TLLM header mismatch')
        for name,shape in spec:
            t=state[name]; n=math.prod(shape)
            require(tuple(t.shape)==shape and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'invalid tensor: '+name)
            expected=t.detach().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()
            actual=f.read(4*n); require(actual==expected,'tensor bytes mismatch: '+name)
            entries.append({'name':name,'shape':list(shape),'offset_bytes':offset,'bytes':4*n,'sha256':sha(actual)})
            offset+=4*n;params+=n
        require(f.read(1)==b'','trailing bytes')
    return {'parameters':params,'bytes':offset,'sha256':file_sha(path),'tensors':entries}

def checkpoint(path):
    import torch
    require(file_sha(path)==CKPT_SHA,'selected checkpoint hash mismatch')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    require(ck['config']==BASE and ck['step']==750 and math.isclose(ck['val_loss'],3.1245485663414003,abs_tol=1e-12),'checkpoint identity mismatch')
    return ck

def compare(a,b):
    import torch
    require(a.shape==b.shape and bool(torch.isfinite(a).all() and torch.isfinite(b).all()),'invalid logits')
    err=(a-b).abs(); maximum=float(err.max()); relative=float((err/b.abs().clamp_min(1e-3)).max())
    require(torch.allclose(a,b,atol=1e-3,rtol=1e-4),'cache/full mismatch')
    return {'max_abs':maximum,'max_relative_floor_1e-3':relative}

def numerical(model,out):
    import torch
    cfg=model.cfg; gen=torch.Generator().manual_seed(1337); cases=[]
    with torch.no_grad():
        for n in sorted(set([1,min(8,cfg.context),min(32,cfg.context),min(128,cfg.context),max(1,cfg.context-1),cfg.context])):
            p=torch.randint(0,cfg.vocab_size,(1,n),generator=gen); full,_=model(p); cache=model.new_cache(1,'cpu'); got=model.prefill(p,cache)
            row={'prompt':p[0].tolist(),'prefill_logits':full[0,-1].tolist(),'prefill_error':compare(got,full[:,-1:]),'decode':[]}
            for _ in range(min(4,cfg.context-n)):
                token=torch.randint(0,cfg.vocab_size,(1,1),generator=gen); p=torch.cat((p,token),1); full,_=model(p); got=model.decode_step(token,cache)
                row['decode'].append({'input_token':int(token.item()),'logits':full[0,-1].tolist(),'cache_error':compare(got,full[:,-1:]),'cache_position':cache['pos']})
            cases.append(row)
    json_write(out/'incremental_reference.json',{'config':cfg.to_dict(),'dtype':'float32','atol':1e-3,'rtol':1e-4,'seed':1337,'cases':cases})

def verify_data(root):
    from training_data import check_manifest
    m,digest=check_manifest(root); require(digest==DATA_SHA,'dataset hash mismatch')
    for n in ('test.bin','test.offsets.tsv'):
        require(file_sha(root/n)==m['files'][n],'test hash mismatch')
    return m

def test_eval(model,root):
    import torch
    import numpy as np
    m=verify_data(root); blob=(root/'test.bin').read_bytes(); ids=np.frombuffer(blob,dtype='<u2').astype('int64'); require(len(ids)==50949 and ids.max()<1024,'test tokens mismatch')
    docs=[];end=0
    with (root/'test.offsets.tsv').open(newline='',encoding='ascii') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            s,n=int(r['start_token']),int(r['length_tokens']);require(s==end and n>1 and s+n<=len(ids),'test range mismatch');require(sha(blob[2*s:2*(s+n)])==r['token_sha256'],'test doc digest');end=s+n;docs.append((int(r['page_id']),s,n))
    require(end==len(ids) and len(docs)==3,'test coverage mismatch')
    results=[]
    with torch.no_grad():
        for page,s,n in docs:
            total=0.; count=0
            for start in range(s,s+n-1,model.cfg.context):
                q=torch.from_numpy(ids[start:min(start+model.cfg.context+1,s+n)]).unsqueeze(0)
                logits,_=model(q[:,:-1]); loss=torch.nn.functional.cross_entropy(logits.reshape(-1,1024),q[:,1:].reshape(-1),reduction='sum');total+=float(loss);count+=q.numel()-1
            require(count==n-1,'target count mismatch');results.append({'page_id':page,'targets':count,'nll_sum':total,'loss':total/count})
    count=sum(r['targets'] for r in results);loss=sum(r['nll_sum'] for r in results)/count
    return {'policy':'Each adjacent target once within document; context reset at non-overlapping blocks <=256; first token excluded; no fitting or selection','targets':count,'loss':loss,'perplexity':math.exp(loss),'documents':results}

def sample(model,root):
    import torch
    table=[bytes([i]) for i in range(256)];merges=[]
    with (root/'merges.tsv').open(encoding='ascii') as f:
        reader=csv.DictReader(f,delimiter='\t')
        require(reader.fieldnames==['id','left','right','count'],'merge header')
        for r in reader:
            i,a,b=(int(r[k]) for k in ('id','left','right'));require(i==len(table) and 0<=a<i and 0<=b<i,'merge order');table.append(table[a]+table[b]);merges.append((i,a,b))
    require(len(table)==1024,'vocab mismatch'); prompt='La selección boliviana de fútbol';ids=list(prompt.encode('utf-8'))
    for i,a,b in merges:
        out=[];j=0
        while j<len(ids):
            if j+1<len(ids) and ids[j]==a and ids[j+1]==b:out.append(i);j+=2
            else:out.append(ids[j]);j+=1
        ids=out
    require(ids==[445,475,98,867,275,328,102,962],'prompt token mismatch')
    with torch.no_grad(): generated=model.generate_greedy(torch.tensor([ids]),50)[0].tolist()
    raw=b''.join(table[i] for i in generated)
    return {'prompt':prompt,'prompt_ids':ids,'generated_ids':generated,'continuation_utf8_replacement':raw.decode('utf-8',errors='replace'),'continuation_hex':raw.hex(),'sampling':'greedy; no quality guarantee'}

def run(args):
    import torch
    check_refs(); torch.set_num_threads(args.threads); torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    out=args.out.resolve(); require(not out.exists(),'output already exists');ck=checkpoint(args.checkpoint);verify_data(args.data)
    sys.path.insert(0,str(REF)); from model import Config,TinyLLM
    # Same official exporter for trained and tiny random configurations.
    out.mkdir(parents=True); manifest={'schema_version':1,'checkpoint_sha256':CKPT_SHA,'dataset_sha256':DATA_SHA,'official_blobs':REF_BLOBS,'torch':str(torch.__version__),'device':'cpu','threads':args.threads,'models':{}}
    jobs=[('trained',BASE,['--ckpt',str(args.checkpoint.resolve())]),('tiny_random',dict(zip(KEYS,(1024,32,2,4,32,4,0))),['--random','--d-model','32','--layers','2','--heads','4','--context','32']),('tiny_window8',dict(zip(KEYS,(1024,32,2,4,32,4,8))),['--random','--d-model','32','--layers','2','--heads','4','--context','32','--window','8'])]
    for name,cfg,opts in jobs:
        dest=out/name
        subprocess.run([sys.executable,str(REF/'export.py'),*opts,'--seed','1337','--out',str(dest)],check=True,env={**os.environ,'OMP_NUM_THREADS':str(args.threads),'MKL_NUM_THREADS':str(args.threads)})
        saved=torch.load(dest/'model.pt',map_location='cpu',weights_only=True); require(saved['config']==cfg,'export config mismatch');model=TinyLLM(Config(**cfg)).eval();model.load_state_dict(saved['model'],strict=True)
        audit=audit_weights(dest/'weights.bin',cfg,saved['model']);
        if name=='trained':
            require(all(torch.equal(t,ck['model'][k]) for k,t in saved['model'].items()),'export changed trained weights'); require(audit['bytes']==20310052 and audit['parameters']==5077504 and audit['sha256']==WEIGHTS_SHA,'trained binary identity mismatch')
        reference=json.loads((dest/'reference.json').read_text());require(reference['config']==cfg,'reference config mismatch')
        with torch.no_grad():
            for entry in reference['entries']:
                p=torch.tensor([entry['prompt']]);logits,_=model(p);compare(logits[0,-1],torch.tensor(entry['last_logits'])); expected=model.generate_greedy(p,min(50,cfg['context']-p.shape[1]+1))[0].tolist();require(expected==entry['greedy'],'greedy mismatch')
        numerical(model,dest);json_write(dest/'config.json',cfg);json_write(dest/'weights_audit.json',audit)
        if name=='trained':
            json_write(dest/'test_metrics.json',test_eval(model,args.data));json_write(dest/'generation.json',sample(model,args.data))
            shutil.copyfile(ROOT/'docs/evidence/F03_T02_colab/run/losses.csv',dest/'losses.csv')
        manifest['models'][name]={'config':cfg,'parameters':audit['parameters'],'weights_sha256':audit['sha256'],'files':{p.name:file_sha(p) for p in sorted(dest.iterdir()) if p.is_file()}}
        print('PASS:',name,audit['parameters'],audit['bytes'],audit['sha256'],flush=True)
    json_write(out/'manifest.json',manifest);print('F03-T03 export complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,default=CKPT);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--threads',type=int,default=2);a=p.parse_args();require(a.threads>0,'invalid thread count');run(a)
