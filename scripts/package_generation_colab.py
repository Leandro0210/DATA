"""Package pinned sources, real BPE and model artifacts for F08-T02 (no corpus)."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from verify_generation import ROOT, ARTIFACTS, MERGES, MERGES_SHA, SOURCES, inputs, require, file_sha, sha
from import_references import run as verify_refs
ADDITIONS=set(SOURCES)-{'CMakeLists.txt'}|{'scripts/package_generation_colab.py','scripts/run_generation_colab.py'}

def prior():
    for file,marker in [('F07_T04_validation.json',b'# F08-T01:'),('F08_T01_sampling_linux.json',b'\n# F08-T02:')]:
        pins=json.loads((ROOT/'docs/evidence'/file).read_text(encoding='utf-8'))['source_sha256_lf']
        for n,h in pins.items():
            raw=(ROOT/n).read_bytes().replace(b'\r\n',b'\n')
            if n=='CMakeLists.txt':raw=raw.split(marker,1)[0]
            require(sha(raw)==h,'prior source drift '+n)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'output must be new and outside repo')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(head.startswith('82874e8') and branch=='feature/text-generation','expected F08-T01 merge and F08-T02 branch')
    prior();inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'real BPE hash');verify_refs(verify_only=True)
    old=json.loads((ROOT/'docs/evidence/F07_T04_validation.json').read_text(encoding='utf-8'))['bundle_members_sha256']
    for n,h in old.items():
        if n=='CMakeLists.txt':continue
        raw=(ROOT/n).read_bytes()
        if sha(raw)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/')) and b'\x00' not in raw,'prior binary drift '+n)
        lf=raw.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior member drift '+n)
    names=set(subprocess.check_output(['git','ls-files','-z','--','include','src','tests','scripts','configs'],cwd=ROOT).decode('utf-8').split('\0'))-{''}
    names|=ADDITIONS|set(old)|{'CMakeLists.txt','docs/evidence/F07_T04_validation.json','docs/evidence/F08_T01_sampling_linux.json','docs/evidence/F08_T01_validation.json',MERGES.relative_to(ROOT).as_posix()}
    manifest={'schema_version':1,'task':'F08-T02','git_head':head,'branch':branch,'files':{}}
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);manifest['files'][n]=file_sha(f)
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in manifest['files'].items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'bundle CRC')
    print(f'PASS: {len(names)} files, real tokenizer, frozen weights and prior source pins; {out}')
if __name__=='__main__':main()
