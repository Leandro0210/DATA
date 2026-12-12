"""Verify and import the Colab artifact ZIP, without torch or overwriting existing files."""
import argparse,json,math,struct,zipfile
from pathlib import Path
from export_inference import OUT, BASE, WEIGHTS_SHA, CKPT_SHA, DATA_SHA, REF_BLOBS, header,layout,require,sha

def verify(z):
    require(z.testzip() is None,'ZIP CRC failure');names=z.namelist();require(len(names)==len(set(names)),'duplicate entries')
    m=json.loads(z.read('manifest.json'));require(m['checkpoint_sha256']==CKPT_SHA and m['dataset_sha256']==DATA_SHA and m['official_blobs']==REF_BLOBS,'manifest identity mismatch')
    expected={'trained':BASE,'tiny_random':dict(BASE,d_model=32,n_layers=2,context=32),'tiny_window8':dict(BASE,d_model=32,n_layers=2,context=32,window=8)}
    require(set(m['models'])==set(expected),'model set mismatch');allowed={'manifest.json'}
    for name,cfg in expected.items():
        model=m['models'][name];require(model['config']==cfg,'config mismatch')
        files={'weights.bin','model.pt','reference.json','incremental_reference.json','config.json','weights_audit.json'}
        if name=='trained':files|={'test_metrics.json','generation.json','losses.csv'}
        require(set(model['files'])==files,'unexpected file set')
        for f,h in model['files'].items():
            path=f'{name}/{f}';allowed.add(path);require(sha(z.read(path))==h,'file digest mismatch: '+path)
        raw=z.read(f'{name}/weights.bin');require(raw[:36]==header(cfg),'header mismatch')
        count=sum(math.prod(shape) for _,shape in layout(cfg));require(len(raw)==36+4*count and count==model['parameters'],'length mismatch');require(sha(raw)==model['weights_sha256'],'weights digest mismatch')
        if name=='trained':require(sha(raw)==WEIGHTS_SHA,'trained weights not exact')
        print('PASS:',name, count,'parameters',sha(raw))
    require(set(names)==allowed,'unexpected ZIP members')
    metrics=json.loads(z.read('trained/test_metrics.json'));require(metrics['targets']==50946 and math.isfinite(metrics['loss']) and metrics['loss']>=0 and math.isclose(metrics['perplexity'],math.exp(metrics['loss']),rel_tol=1e-10),'test metrics mismatch')
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=OUT);a=p.parse_args();require(not a.out.exists(),'destination already exists')
    with zipfile.ZipFile(a.archive) as z:
        verify(z);a.out.mkdir(parents=True);z.extractall(a.out)
    print('PASS: inference artifacts verified and extracted',a.out)
if __name__=='__main__':main()
