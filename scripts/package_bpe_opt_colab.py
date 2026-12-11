"""Package local source + frozen dataset for Colab without pushing unvalidated code."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from train_bpe_cpu import ROOT, DATA, PIN, verify_train, digest, require
from benchmark_bpe_cpu import REFERENCE, REPORT
from import_references import run as verify_references


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();out=args.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'bundle must be new and outside repo')
    manifest=verify_train(DATA,PIN)
    expected=json.loads(REPORT.read_text(encoding='utf-8'))
    require(digest(REFERENCE.read_bytes())==expected['merge_sha256'],'reference model corrupted')
    verify_references(verify_only=True)
    # Only tracked files and the explicit new patch files; reject unexpected untracked content.
    def git_names(*args):
        return set(filter(None,subprocess.check_output(['git','ls-files','-z',*args],cwd=ROOT).decode('utf-8').split('\0')))
    additions={'include/data/bpe_cuda_opt.hpp','src/tokenizer/bpe_cuda_opt.cu','src/tokenizer/bpe_cuda_opt_cli.cpp','tests/cuda/test_bpe_cuda_opt.cpp','scripts/benchmark_bpe_cuda_opt.py','scripts/package_bpe_opt_colab.py','notebooks/02_bpe_cuda_optimized.ipynb','docs/F02_T04_BPE_CUDA_OPT.md','docs/MANIFEST_F02_T04.md'}
    require(not (git_names('--others','--exclude-standard')-additions),'unexpected untracked files; inspect git status before packaging')
    names=git_names('--cached')|additions
    require('src/tokenizer/bpe_cuda.cu' in names,'CUDA patch missing')
    for name,sha in manifest['files'].items():
        f=DATA/name;require(digest(f.read_bytes())==sha,f'dataset hash mismatch: {name}');names.add(f.relative_to(ROOT).as_posix())
    names.add((DATA/'manifest.json').relative_to(ROOT).as_posix())
    pin=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))
    names.update('reference/upstream/'+name for name in pin['files'])
    evidence={'schema_version':1,'base_git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),'files':{}}
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            f=ROOT/name
            require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(part=='.git' or part.startswith('.env') and part!='.env.example' for part in Path(name).parts),f'unsafe bundle member: {name}')
            b=f.read_bytes();evidence['files'][name]=digest(b);z.writestr(name,b)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(evidence,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'ZIP CRC failure')
    print('PASS:',len(evidence['files']),'files; frozen dataset and model verified');print(out)

if __name__=='__main__':main()
