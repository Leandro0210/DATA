"""F03-T02: gate, train and audit the unchanged F03-T01 trainer on CUDA."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import train_transformer as trainer
from training_data import ROOT, DATA, load_data, require, sha

DATA_SHA = 'b5c911a380ea025f293f75b9eadb12233c0fd2de8e57c1debab8e0e539ab4236'
SOURCE_SHA = {
    'scripts/train_transformer.py': '03c4c727627265dbd8a97494f33a1952368af7f088785b30662a53f3bb41ef0a',
    'scripts/training_data.py': 'fd774722a2bfe6eae82259f3557b8bc3b859d2155b5dfc61a3ad47c6724d9f3d',
    'configs/training_base.json': '2f9e5ea67965d08d51ac59b8fa63b9a638d9d0692a4e7fd230a0e48fc72999b6',
}
PREFLIGHT_STEPS = 8
STEPS = 3000
INTERVAL = 250
PARAMETERS = 5077504


def check_sources():
    for name, digest in SOURCE_SHA.items():
        require(sha((ROOT/name).read_bytes().replace(b'\r\n', b'\n') if name.endswith('.json') else (ROOT/name).read_bytes()) == digest, f'validated source changed: {name}')
    return json.loads(trainer.CONFIG.read_text(encoding='utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_history(history, baseline, summary, expected_steps, cfg):
    t = cfg['training']
    require([r['step'] for r in history] == expected_steps, 'unexpected evaluation steps')
    require(baseline['step'] == 0 and math.isfinite(baseline['val_loss']) and baseline['val_loss'] >= 0, 'invalid baseline')
    require(math.isclose(math.exp(baseline['val_loss']), baseline['perplexity'], rel_tol=1e-10), 'baseline perplexity mismatch')
    skipped, elapsed = 0, 0.0
    for r in history:
        require(all(math.isfinite(r[k]) for k in ('train_loss','val_loss','val_perplexity','lr','elapsed_s')), 'nonfinite history')
        require(r['train_loss'] >= 0 and r['val_loss'] >= 0, 'negative loss')
        require(math.isclose(math.exp(r['val_loss']), r['val_perplexity'], rel_tol=1e-10), 'perplexity mismatch')
        require(r['tokens_seen'] == r['step']*t['batch']*cfg['model']['context'], 'token count mismatch')
        require(math.isclose(r['lr'], trainer.lr_at(r['step']-1, t), rel_tol=1e-12), 'LR mismatch')
        require(type(r['amp_skipped_steps']) is int and skipped <= r['amp_skipped_steps'] <= r['step'], 'invalid skipped steps')
        require(r['elapsed_s'] >= elapsed, 'elapsed time decreased')
        skipped, elapsed = r['amp_skipped_steps'], r['elapsed_s']
    best = min(history, key=lambda r:r['val_loss'])
    require(summary['completed_steps'] == expected_steps[-1] and summary['mode'] == 'base', 'incomplete/wrong training mode')
    require(summary['parameters'] == PARAMETERS, 'parameter count mismatch')
    require(summary['best_step'] == best['step'] and summary['best_val_loss'] == best['val_loss'], 'best checkpoint selection mismatch')
    require(math.isclose(summary['best_val_perplexity'], best['val_perplexity'], rel_tol=1e-10), 'best perplexity mismatch')
    require(summary['amp_skipped_steps'] == skipped, 'summary skipped count mismatch')
    require(skipped < expected_steps[-1], 'all AMP updates skipped')
    return best


def check_identity(identity, cfg):
    require(identity['model'] == cfg['model'] and identity['training'] == cfg['training'], 'configuration mismatch')
    require(identity['dataset_manifest_sha256'] == DATA_SHA and identity['model_blob'] == trainer.MODEL_BLOB, 'data/model mismatch')
    require(identity['device'] == 'cuda' and identity['smoke'] is False, 'not a CUDA base run')
    require(identity['trainer_sha256'] == SOURCE_SHA['scripts/train_transformer.py'] and identity['sampler_sha256'] == SOURCE_SHA['scripts/training_data.py'], 'trainer/sampler mismatch')


def audit(out, expected_steps, cfg):
    import torch
    summary = read_json(out/'summary.json')
    identity = read_json(out/'config.json')
    check_identity(identity, cfg)
    require(summary['identity'] == identity, 'identity mismatch')
    require([summary[k] for k in ('train_tokens','val_tokens','train_windows','val_windows')] == [872312,48125,855928,47101], 'dataset counts mismatch')
    history = read_json(out/'history.json')
    baseline = read_json(out/'baseline.json')
    best = check_history(history, baseline, summary, expected_steps, cfg)
    with (out/'losses.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(history), 'CSV length mismatch')
    for row, expected in zip(rows, history):
        require(set(row) == set(expected) and all(float(row[k]) == v for k,v in expected.items()), 'CSV mismatch')
    # Trust only checkpoints created by this run; weights_only avoids arbitrary pickle globals.
    checkpoint = torch.load(out/'ckpt.pt', map_location='cpu', weights_only=True)
    selected = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    require(checkpoint['identity'] == identity and checkpoint['history'] == history and checkpoint['step'] == expected_steps[-1], 'checkpoint/history mismatch')
    require(checkpoint['best'] == best['val_loss'] and checkpoint['best_step'] == best['step'], 'checkpoint best metadata mismatch')
    require(checkpoint['skipped'] == summary['amp_skipped_steps'], 'checkpoint skipped count mismatch')
    require(selected['step'] == best['step'] and selected['val_loss'] == best['val_loss'] and selected['config'] == cfg['model'], 'selected checkpoint metadata mismatch')
    mod = trainer.load_model()
    model = mod.TinyLLM(mod.Config(**cfg['model']))
    model.load_state_dict(selected['model'], strict=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    require(model.num_parameters() == PARAMETERS, 'official model size mismatch')
    tensors = []
    for name, tensor in selected['model'].items():
        require(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), f'invalid selected tensor: {name}')
        require(torch.equal(tensor, checkpoint['best_model'][name]), f'best tensor mismatch: {name}')
        tensors.append({'name':name,'shape':list(tensor.shape),'dtype':str(tensor.dtype),'numel':tensor.numel()})
    require(sum(x['numel'] for x in tensors) == PARAMETERS, 'tensor total mismatch')
    for name, tensor in checkpoint['model'].items():
        require(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), f'invalid final tensor: {name}')
    artifacts = {}
    for name, key in [('ckpt.pt','checkpoint_sha256'),('best.pt','best_sha256')]:
        path = out/name
        digest = sha(path.read_bytes())
        require(digest == summary[key], f'{name} SHA mismatch')
        artifacts[name] = {'sha256':digest,'bytes':path.stat().st_size}
    return {'schema_version':1,'completed_steps':expected_steps[-1],'best_step':best['step'],
            'best_val_loss':best['val_loss'],'best_val_perplexity':best['val_perplexity'],
            'amp_skipped_steps':summary['amp_skipped_steps'], 'optimizer_updates':expected_steps[-1]-summary['amp_skipped_steps'],
            'dataset_manifest_sha256':DATA_SHA,'parameters':PARAMETERS,'tensors':tensors,'artifacts':artifacts}


def valid_stop(until):
    require(type(until) is int and INTERVAL <= until <= STEPS and until % INTERVAL == 0, 'until must be a 250-step boundary, up to 3000')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['preflight','train','audit'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--metrics', type=Path, required=True)
    p.add_argument('--until', type=int, default=STEPS)
    p.add_argument('--preflight', type=Path)
    a = p.parse_args()
    out, metrics = a.out.resolve(), a.metrics.resolve()
    require(not metrics.exists(), 'metrics path already exists; choose a new session file')
    cfg = check_sources()
    train, val, h = load_data(a.data)
    require(h == DATA_SHA and (len(train.tokens),len(val.tokens),train.windows.total,val.windows.total)==(872312,48125,855928,47101), 'dataset mismatch')
    import torch
    torch.set_num_threads(2)
    if a.mode == 'audit':
        valid_stop(a.until)
        result = audit(out, list(range(INTERVAL,a.until+1,INTERVAL)), cfg)
    else:
        require(torch.cuda.is_available(), 'CUDA GPU required')
        gpu = torch.cuda.get_device_name(0)
        require('T4' in gpu and torch.cuda.get_device_capability(0)==(7,5), 'select a Tesla T4 runtime')
        if a.mode == 'preflight':
            require(not out.exists(), 'preflight output must be new')
            stop, resume = PREFLIGHT_STEPS, False
            start = 0
        else:
            valid_stop(a.until)
            require(a.preflight is not None, 'successful preflight metrics required')
            pre = read_json(a.preflight)
            require(pre['mode']=='preflight' and pre['completed_steps']==PREFLIGHT_STEPS and pre['optimizer_updates']>0 and pre['dataset_manifest_sha256']==DATA_SHA and pre['gpu']==gpu and pre['torch']==str(torch.__version__) and pre['source_sha256']==SOURCE_SHA, 'preflight does not match this training environment')
            stop = a.until
            resume = (out/'ckpt.pt').is_file()
            start = 0
            if resume:
                saved = torch.load(out/'ckpt.pt', map_location='cpu', weights_only=True)
                check_identity(saved['identity'], cfg)
                start = saved['step']; valid_stop(start)
                require(start <= stop, 'requested stop precedes checkpoint')
                del saved
            else:
                require(not out.exists(), 'run directory exists without ckpt.pt; preserve it and choose a new run name')
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0); torch.cuda.synchronize()
        began = time.perf_counter()
        summary = trainer.run(SimpleNamespace(smoke=False,cpu_threads=2,device='cuda',data=a.data,out=out,resume=resume,stop_after=stop))
        torch.cuda.synchronize()
        duration = time.perf_counter()-began
        peak_allocated = torch.cuda.max_memory_allocated(0)
        peak_reserved = torch.cuda.max_memory_reserved(0)
        expected = [PREFLIGHT_STEPS] if a.mode=='preflight' else list(range(INTERVAL,stop+1,INTERVAL))
        result = audit(out, expected, cfg)
        require(summary['completed_steps']==stop, 'training stopped early')
        result.update({'mode':a.mode,'start_step':start,'resume':resume,'wall_seconds_this_invocation':duration,
                       'peak_allocated_bytes':peak_allocated,'peak_reserved_bytes':peak_reserved,
                       'gpu_total_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
                       'gpu':gpu,'torch':str(torch.__version__),'cuda':torch.version.cuda,'source_sha256':SOURCE_SHA})
    metrics.parent.mkdir(parents=True,exist_ok=True)
    trainer.atomic_json(result,metrics)
    print('PASS:',a.mode,'step',result['completed_steps'],'best',result['best_step'],flush=True)
    print('Evidence:',metrics,flush=True)

if __name__=='__main__': main()
