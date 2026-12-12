"""Train the pinned TinyLLM using document-aware DATA batches; smoke or base run."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
from training_data import ROOT, DATA, PIN, load_data, require, sha
from import_references import blob_id

CONFIG=ROOT/'configs/training_base.json'
MODEL=ROOT/'reference/upstream/final_project/reference/model.py'
MODEL_BLOB='b6cb3c99684cc3a0dd9edf8de2d72ffad88b2115'

def load_model():
    import sys
    require(blob_id(MODEL.read_bytes())==MODEL_BLOB,'official model blob mismatch')
    spec=importlib.util.spec_from_file_location('data_course_model',MODEL)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
    return mod

def lr_at(step,t):
    if step<t['warmup']: return t['lr']*(step+1)/t['warmup']
    progress=(step-t['warmup'])/max(1,t['steps']-t['warmup'])
    return t['min_lr']+0.5*(t['lr']-t['min_lr'])*(1+math.cos(math.pi*min(1,progress)))

def atomic_save(torch,obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def atomic_json(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(tmp,path)

def run(args):
    import torch
    cfg=json.loads(CONFIG.read_text(encoding='utf-8')); t=dict(cfg['training'])
    if args.smoke: t.update(cfg['smoke'])
    if args.cpu_threads: torch.set_num_threads(args.cpu_threads)
    device=args.device; require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    require(args.smoke or device=='cuda','full training requires CUDA')
    if device=='cpu': t['amp']=False
    torch.manual_seed(t['seed']); rng=random.Random(t['seed']); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    train,val,dataset_sha=load_data(args.data,PIN,cfg['model']['context'])
    mod=load_model(); model=mod.TinyLLM(mod.Config(**cfg['model'])).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=t['lr'],betas=(0.9,0.95),weight_decay=t['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=t['amp'])
    out=args.out.resolve(); ckpt=out/'ckpt.pt'; bestfile=out/'best.pt'
    identity={'model':cfg['model'],'training':t,'dataset_manifest_sha256':dataset_sha,'model_blob':MODEL_BLOB,'device':device,'smoke':args.smoke,'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'trainer_sha256':sha(Path(__file__).read_bytes()),'sampler_sha256':sha((ROOT/'scripts/training_data.py').read_bytes())}
    history=[]; best=float('inf'); start=0; elapsed=0.; skipped=0
    if args.resume:
        require(ckpt.is_file(),'resume checkpoint missing')
        # Only load our own locally generated checkpoint, never untrusted files.
        saved=torch.load(ckpt,map_location='cpu',weights_only=True)
        require(saved['identity']==identity,'checkpoint configuration mismatch')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler']); rng.setstate(saved['rng']); torch.set_rng_state(saved['torch_rng'])
        if device=='cuda': torch.cuda.set_rng_state_all(saved['cuda_rng'])
        history=saved['history']; best=saved['best']; start=saved['step']; elapsed=saved['elapsed']; skipped=saved['skipped']
        # Rebuild the best artifact if a crash interrupted publication.
        require(saved['best_model'] is not None,'checkpoint missing best model')
        best_model=saved['best_model']; atomic_save(torch,{'model':best_model,'config':cfg['model'],'step':saved['best_step'],'val_loss':best},bestfile)
    else:
        out.mkdir(parents=True,exist_ok=False); best_model=None
    best_step=next((row['step'] for row in history if row['val_loss']==best),0)
    atomic_json(identity,out/'config.json')
    def evaluate():
        # Fixed held-out windows at every evaluation, no consumption of train RNG.
        gen=random.Random(t['seed']+1); model.eval(); vals=[]
        with torch.no_grad():
            for _ in range(t['eval_batches']):
                x,y=val.batch(gen,t['batch'],device)
                _,loss=model(x,y); vals.append(float(loss.item()))
        model.train(); value=sum(vals)/len(vals); require(math.isfinite(value),'nonfinite validation loss'); return value
    def publish():
        atomic_json(history,out/'history.json')
        tmp=out/'losses.csv.tmp'
        if history:
            with tmp.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
            os.replace(tmp,out/'losses.csv')
    if start==0:
        baseline=evaluate(); atomic_json({'step':0,'val_loss':baseline,'perplexity':math.exp(baseline)},out/'baseline.json')
    begin=time.perf_counter(); running=[]; model.train()
    stop=min(t['steps'],args.stop_after if args.stop_after else t['steps'])
    require(stop>=start,'stop before checkpoint')
    for step in range(start,stop):
        lr=lr_at(step,t)
        for group in opt.param_groups: group['lr']=lr
        x,y=train.batch(rng,t['batch'],device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=t['amp']): _,loss=model(x,y)
        value=float(loss.item()); require(math.isfinite(value),'nonfinite train loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if not t['amp']: require(math.isfinite(float(norm.item())),'nonfinite gradient')
        before=scaler.get_scale(); scaler.step(opt); scaler.update(); skipped+=int(scaler.get_scale()<before)
        running.append(value); done=step+1
        if done%t['eval_every']==0 or done==stop:
            v=evaluate(); duration=elapsed+time.perf_counter()-begin
            row={'step':done,'train_loss':sum(running)/len(running),'val_loss':v,'val_perplexity':math.exp(v),'lr':lr,'elapsed_s':duration,'tokens_seen':done*t['batch']*cfg['model']['context'],'amp_skipped_steps':skipped}; history.append(row); running=[]
            if v<best:
                best=v; best_step=done; best_model={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
            saved={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':done,'config':cfg['model'],'identity':identity,'history':history,'best':best,'best_step':best_step,'best_model':best_model,'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else [],'elapsed':duration,'skipped':skipped}
            atomic_save(torch,saved,ckpt); atomic_save(torch,{'model':best_model,'config':cfg['model'],'step':best_step,'val_loss':best},bestfile); publish(); print(json.dumps(row),flush=True)
    publish()
    summary={'mode':'smoke' if args.smoke else 'base','completed_steps':stop,'parameters':model.num_parameters(),'train_tokens':len(train.tokens),'val_tokens':len(val.tokens),'train_windows':train.windows.total,'val_windows':val.windows.total,'best_step':best_step,'best_val_loss':best,'best_val_perplexity':math.exp(best),'amp_skipped_steps':skipped,'identity':identity,'checkpoint_sha256':sha(ckpt.read_bytes()),'best_sha256':sha(bestfile.read_bytes())}
    atomic_json(summary,out/'summary.json'); print(json.dumps(summary,indent=2)); return summary

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=DATA); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',choices=['cpu','cuda'],default='cuda'); p.add_argument('--smoke',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--stop-after',type=int); p.add_argument('--cpu-threads',type=int,default=2); args=p.parse_args(); require(args.stop_after is None or args.stop_after>0,'invalid stop'); run(args)
if __name__=='__main__': main()
