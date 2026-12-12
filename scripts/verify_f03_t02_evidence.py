"""Verify F03-T02 evidence and local artifact integrity (stdlib only)."""
import hashlib,json,zipfile,math,csv,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'docs/evidence'
def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def main():
    r=json.loads((E/'F03_T02_validation.json').read_text(encoding='utf-8'))
    p=E/'F03_T02_ColabEvidence.zip'
    require(sha(p.read_bytes())==r['original_zip_sha256'],'original evidence ZIP')
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None and set(z.namelist())==set(r['evidence_sha256']),'ZIP inventory')
        for n,d in r['evidence_sha256'].items():
            v=z.read(n); require(sha(v)==d,'original '+n)
            local=(E/'F03_T02_colab'/n).read_bytes()
            require(local==v or (n.endswith(('.txt','.json','.csv')) and local.replace(b'\r\n',b'\n')==v.replace(b'\r\n',b'\n')),'tracked '+n)
            print('PASS: evidence',n)
        j=lambda n:json.loads(z.read(n))
        m=j(r['session']+'COLAB_BUNDLE_MANIFEST.json')
        require(m['files']==r['bundle_files'],'bundle inventory')
        require(not any(n.endswith(('/test.bin','/test.offsets.tsv')) for n in m['files']),'test included')
        for n,d in m['files'].items():
            v=(ROOT/n).read_bytes(); candidates=[v]
            if not n.startswith(('data/','reference/upstream/')):
                lf=v.replace(b'\r\n',b'\n'); candidates.extend([lf,lf.replace(b'\n',b'\r\n')])
            require(any(sha(c)==d for c in candidates),'bundle '+n); print('PASS: bundle',n)
        h=j('run/history.json'); s=j('run/summary.json'); b=j('run/baseline.json')
        require(h==r['history'] and s==r['summary'] and b==r['baseline'],'history')
        require([x['step'] for x in h]==list(range(250,3001,250)),'steps')
        require(all(x['amp_skipped_steps']==0 and x['tokens_seen']==x['step']*8192 and math.isclose(math.exp(x['val_loss']),x['val_perplexity'],rel_tol=1e-12) for x in h),'metrics')
        best=min(h,key=lambda x:x['val_loss']); require(best['step']==s['best_step']==750 and best['val_loss']==s['best_val_loss'],'best selection')
        require(j(r['session']+'training_metrics.json')==r['training_metrics'] and j(r['session']+'preflight_metrics.json')==r['preflight_metrics'],'GPU metrics')
    ckpt=ROOT/r['checkpoint_local_path']; require(ckpt.is_file(),'copy best.pt to '+str(ckpt))
    require(ckpt.stat().st_size==r['checkpoint_bytes'] and sha(ckpt.read_bytes())==r['checkpoint_sha256']==s['best_sha256'],'best.pt identity')
    print('PASS: selected checkpoint SHA-256 and size')
    print('F03-T02 validation complete')
if __name__=='__main__': main()
