"""Build an explicit, hash-verified Colab bundle without committing new code or including corpus/checkpoints."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from verify_cuda_transformer import ROOT, ARTIFACTS, frozen, require, sha
from benchmark_cuda_inference import controls
from verify_cuda_norm_attention_opt import frozen as frozen_norm
from import_references import run as verify_refs

ADDITIONS={'include/data/cuda_norm_attention_opt.hpp','src/inference/cuda_norm_attention_opt.cu','src/inference/cuda_norm_attention_opt_probe.cpp','src/inference/cuda_norm_attention_benchmark.cpp','tests/cuda/test_cuda_norm_attention_opt.cpp','scripts/verify_cuda_norm_attention_opt.py','scripts/benchmark_cuda_norm_attention.py','scripts/package_cuda_norm_attention_colab.py','scripts/run_cuda_norm_attention_colab.py','tests/unit/test_cuda_norm_attention_benchmark.py'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'output must be new and outside repo')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(head.startswith('faf2f53') and branch=='feature/cuda-norm-attention-opt','expected F06-T04 merge base and F07-T02 branch')
    controls(ARTIFACTS,True);controls(ARTIFACTS,False);frozen_norm(ARTIFACTS);verify_refs(verify_only=True)
    base=json.loads((ROOT/'docs/evidence/F07_T01_validation.json').read_text(encoding='utf-8'))['source_sha256_lf']
    for n,h in base.items():
        raw=(ROOT/n).read_bytes().replace(b'\r\n',b'\n')
        if n=='CMakeLists.txt':raw=raw.split(b'\n# F07-T02:',1)[0]
        require(sha(raw)==h,f'base source drift: {n}')
    old=json.loads((ROOT/'docs/evidence/F07_T01_validation.json').read_text(encoding='utf-8'))['bundle_members_sha256']
    for n,h in old.items():
        if n=='CMakeLists.txt':continue
        raw=(ROOT/n).read_bytes()
        if sha(raw)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/')) and b'\x00' not in raw,f'prior binary drift: {n}')
        lf=raw.replace(b'\r\n',b'\n')
        require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),f'prior source drift: {n}')
    names=set(subprocess.check_output(['git','ls-files','-z','--','include','src','tests','scripts','configs'],cwd=ROOT).decode('utf-8').split('\0'))- {''}
    names|=ADDITIONS|{'CMakeLists.txt','reference/upstream_manifest.json','docs/evidence/F03_T03_validation.json','docs/evidence/F05_T03_validation.json','docs/evidence/F06_T01_validation.json','docs/evidence/F06_T02_validation.json','docs/evidence/F06_T03_validation.json','docs/evidence/F06_T04_validation.json','docs/evidence/F07_T01_validation.json'}
    ref=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))
    names.update('reference/upstream/'+n for n in ref['files'])
    names.add((ARTIFACTS/'manifest.json').relative_to(ROOT).as_posix())
    for model in ('trained','tiny_random','tiny_window8'):
        for member in ('weights.bin','reference.json','incremental_reference.json'):
            names.add((ARTIFACTS/model/member).relative_to(ROOT).as_posix())
    names.add((ARTIFACTS/'trained/generation.json').relative_to(ROOT).as_posix())
    for model in ('trained','tiny_random'):names.add((ARTIFACTS/model/'config.json').relative_to(ROOT).as_posix())
    manifest={'schema_version':1,'task':'F07-T02','git_head':head,'branch':branch,'files':{}}
    out.parent.mkdir(parents=True,exist_ok=True)
    # Prepare hashes before opening the archive; no corpus, checkpoints, credentials or unrelated evidence.
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),f'unsafe/missing member: {n}')
        manifest['files'][n]=sha(f.read_bytes())
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in manifest['files'].items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,f'file changed during packaging: {n}');z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'bundle CRC')
    print(f'PASS: {len(names)} files, pinned references, weights and base source; {out}')
if __name__=='__main__':main()
