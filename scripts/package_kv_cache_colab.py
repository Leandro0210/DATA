"""Package F08-T03 with exact prior bundle members and a new CMake suffix."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from benchmark_kv_cache import ROOT, ARTIFACTS, ADDITIONS, inputs, sha, file_sha, require
from verify_generation import MERGES, MERGES_SHA
from import_references import run as verify_refs

PIN_FILE='docs/evidence/F08_T02_validation.json'
NEW=set(ADDITIONS)|{'scripts/package_kv_cache_colab.py','scripts/run_kv_cache_colab.py',PIN_FILE}

def prior(allow_missing=False):
    old=json.loads((ROOT/PIN_FILE).read_text(encoding='utf-8'))['bundle_members_sha256'];missing=[]
    for n,h in old.items():
        f=ROOT/n
        if not f.is_file():
            require(allow_missing and (n.startswith('reference/upstream/') or n==MERGES.relative_to(ROOT).as_posix()),'missing '+n);missing.append(n);continue
        raw=f.read_bytes()
        if n=='CMakeLists.txt':
            lf=raw.replace(b'\r\n',b'\n');marker=b'\n# F08-T03:';require(lf.count(marker)==1,'CMake marker');raw=lf.split(marker,1)[0]
        if sha(raw)==h:continue
        require(not n.startswith(('artifacts/','reference/upstream/','models/')) and b'\x00' not in raw,'binary drift '+n)
        lf=raw.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'prior member drift '+n)
    print(f'PASS: {len(old)-len(missing)}/{len(old)} prior bundle members, CMake prefix preserved; {len(missing)} missing')
    return old

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'output must be new and outside repo')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(head.startswith('177632a') and branch=='feature/kv-cache-benchmark','expected F08-T02 merge and F08-T03 branch')
    old=prior();inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'real tokenizer pin');verify_refs(verify_only=True)
    names=set(old)|NEW| (set(subprocess.check_output(['git','ls-files','-z','--','include','src','tests','scripts','configs'],cwd=ROOT).decode('utf-8').split('\0'))-{''})
    manifest={'schema_version':1,'task':'F08-T03','git_head':head,'branch':branch,'files':{}}
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);manifest['files'][n]=file_sha(f)
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in manifest['files'].items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'bundle CRC')
    print(f'PASS: {len(names)} files, prior bundle pins, real tokenizer and frozen weights; {out}')
if __name__=='__main__':main()
