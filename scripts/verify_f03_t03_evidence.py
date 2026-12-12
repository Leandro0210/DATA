"""Validate F03-T03 evidence and local artifacts without PyTorch."""
import hashlib,json,math,zipfile,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'docs/evidence'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def text_digest(b,h):
    lf=b.replace(b'\r\n',b'\n')
    return h in (sha(b),sha(lf),sha(lf.replace(b'\n',b'\r\n')))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifact-zip',type=Path);a=p.parse_args()
    r=json.loads((E/'F03_T03_validation.json').read_text(encoding='utf-8'))
    for n,h in r['source_sha256_lf'].items():
        require(sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n'))==h,'source mismatch '+n);print('PASS: source',n)
    p=E/'F03_T03_ColabEvidence.zip';require(sha(p.read_bytes())==r['evidence_zip_sha256'],'evidence ZIP hash')
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(r['evidence_members_sha256']),'evidence ZIP members')
        for n,h in r['evidence_members_sha256'].items():
            require(sha(z.read(n))==h,'evidence member '+n)
            copy=E/'F03_T03_colab'/n
            if copy.exists(): require(text_digest(copy.read_bytes(),h),'evidence copy '+n)
        require(json.loads(z.read('logs/COLAB_BUNDLE_MANIFEST.json'))==r['bundle'],'bundle manifest mismatch')
    print('PASS: original evidence ZIP and all members')
    for n,h in r['bundle']['files'].items():
        b=(ROOT/n).read_bytes(); exact=n.startswith(('artifacts/','data/','reference/upstream/'))
        require(sha(b)==h if exact else text_digest(b,h),'bundle mismatch '+n);print('PASS: bundle',n)
    from export_inference import check_refs
    check_refs()
    ar=ROOT/'artifacts/inference/f03_base_v1'
    require({x.relative_to(ar).as_posix() for x in ar.rglob('*') if x.is_file()}==set(r['artifact_members_sha256']),'artifact members mismatch')
    for n,h in r['artifact_members_sha256'].items():
        require(sha((ar/n).read_bytes())==h,'artifact mismatch '+n);print('PASS: artifact',n)
    if a.artifact_zip:
        require(sha(a.artifact_zip.read_bytes())==r['artifact_zip_sha256'],'artifact ZIP hash')
        from verify_inference_artifacts import verify
        with zipfile.ZipFile(a.artifact_zip) as z: verify(z)
    m=r['test_metrics'];require(sum(d['targets'] for d in m['documents'])==m['targets']==50946,'test targets')
    require(math.isclose(sum(d['nll_sum'] for d in m['documents'])/m['targets'],m['loss'],rel_tol=1e-12),'test loss')
    require(math.isclose(math.exp(m['loss']),m['perplexity'],rel_tol=1e-12),'test perplexity')
    print('PASS: test metrics and all local artifacts')
    print('F03-T03 validation complete')
if __name__=='__main__':main()
