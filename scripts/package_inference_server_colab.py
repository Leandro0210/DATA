"""Package the real concurrent inference validation, preserving prior source pins."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from verify_inference_server import ROOT, MERGES, MERGES_SHA, ADDITIONS, PIN, prior, inputs, ARTIFACTS, require, file_sha, sha
from import_references import run as verify_refs

PRIOR_PIN='docs/evidence/F08_T03_validation.json'
NEW=set(ADDITIONS)|{PIN,PRIOR_PIN,'scripts/package_inference_server_colab.py','scripts/run_inference_server_colab.py','notebooks/16_inference_server.ipynb'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'new output outside repo required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(head.startswith('a05bf9d') and branch=='feature/real-inference-server','expected PR31 merge and F09-T02 branch')
    prior();inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'real tokenizer pin');verify_refs(verify_only=True)
    old=json.loads((ROOT/'docs/evidence/F08_T03_validation.json').read_text(encoding='utf-8'))['bundle_members_sha256']
    names=set(old)|NEW|(set(subprocess.check_output(['git','ls-files','-z','--','include','src','tests','scripts','configs'],cwd=ROOT).decode('utf-8').split('\0'))-{''})
    manifest=dict(schema_version=1,task='F09-T02',git_head=head,branch=branch,files={})
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);manifest['files'][n]=file_sha(f)
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in manifest['files'].items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'bundle CRC')
    print(f'PASS: {len(names)} files, previous source pins and real tokenizer; {out}')
if __name__=='__main__':main()
