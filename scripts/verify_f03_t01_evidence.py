"""Audit F03-T01 evidence, frozen bundle identity and local sources (stdlib only)."""
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'docs/evidence'
def sha(b): return hashlib.sha256(b).hexdigest()
def lf(b): return b.replace(b'\r\n',b'\n')
def require(ok, message):
    if not ok: raise RuntimeError(message)
def main():
    report=json.loads((E/'F03_T01_validation.json').read_text(encoding='utf-8'))
    original=E/'F03_T01_ColabEvidence.zip'
    require(sha(original.read_bytes())==report['original_zip_sha256'],'original ZIP hash')
    with zipfile.ZipFile(original) as z:
        require(z.testzip() is None and set(z.namelist())==set(report['evidence_sha256_lf']),'ZIP inventory/CRC')
        for name,digest in report['evidence_sha256_lf'].items():
            require(sha(lf(z.read(name)))==digest,'original evidence '+name)
            require(sha(lf((E/'F03_T01_colab'/name).read_bytes()))==digest,'tracked evidence '+name)
            print('PASS: evidence',name)
        j=lambda name: json.loads(z.read(name))
        m=j('COLAB_BUNDLE_MANIFEST.json'); cfg=j('config.json'); h=j('history.json'); s=j('summary.json'); f=j('first_summary.json'); b=j('baseline.json')
        require(m['files']==report['bundle_files'] and len(m['files'])==24,'bundle manifest')
        require(not any(n.endswith(('/test.bin','/test.offsets.tsv')) for n in m['files']),'test included')
        for name,digest in m['files'].items():
            content=(ROOT/name).read_bytes()
            # Frozen dataset and upstream reference bytes must be exact. Git may convert tracked text.
            candidates=[content]
            if not name.startswith(('data/','reference/upstream/')): candidates.extend([lf(content),lf(content).replace(b'\n',b'\r\n')])
            require(any(sha(c)==digest for c in candidates),'bundle hash '+name)
            print('PASS: bundle',name)
        require(m['dataset_manifest_sha256']==cfg['dataset_manifest_sha256'],'dataset identity')
        require(cfg==j('first_config.json')==f['identity']==s['identity'],'run identity')
        require(cfg['trainer_sha256']==m['files']['scripts/train_transformer.py'] and cfg['sampler_sha256']==m['files']['scripts/training_data.py'],'trainer identity')
        model=(ROOT/'reference/upstream/final_project/reference/model.py').read_bytes()
        require(hashlib.sha1(b'blob '+str(len(model)).encode()+b'\0'+model).hexdigest()==cfg['model_blob'],'official model blob')
        require(b==j('first_baseline.json') and j('first_history.json')==h[:1],'resume prefix')
        require([r['step'] for r in h]==[2,4] and [r['tokens_seen'] for r in h]==[1024,2048],'step/token counts')
        require(f['completed_steps']==2 and s['completed_steps']==4 and s['parameters']==5077504,'smoke summary')
        require(s['best_step']==4 and s['best_val_loss']==h[-1]['val_loss'],'best checkpoint selection')
        require(math.isclose(math.exp(b['val_loss']),b['perplexity'],rel_tol=1e-12),'baseline perplexity')
        for r in h: require(math.isclose(math.exp(r['val_loss']),r['val_perplexity'],rel_tol=1e-12),'perplexity')
        rows=list(csv.DictReader(io.StringIO(z.read('losses.csv').decode())))
        require(len(rows)==len(h) and all(float(c[k])==r[k] for c,r in zip(rows,h) for k in r),'CSV history')
        require('Ran 12 tests in 7.939s\n\nOK' in lf(z.read('tests.txt')).decode(),'Colab tests')
        require('PASS: 7 pinned course files' in z.read('references.txt').decode(),'references')
        require(report['colab']['summary']==s and report['colab']['history']==h and report['colab']['baseline']==b and report['colab']['first_summary']==f,'reported results')
    print('PASS: smoke history, perplexity, resume prefix and official model identity')
    print('NOTE: checkpoint SHA-256 values are reported; checkpoint bytes are not included.')
    print('F03-T01 validation complete')
if __name__=='__main__': main()
