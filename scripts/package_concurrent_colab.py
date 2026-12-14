"""Package F09-T04 with explicit dependency closure and inherited hashes."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from benchmark_concurrent import ROOT, PIN, SOURCES, prior, read, ARTIFACTS, MERGES, MERGES_SHA, require, file_sha, sha, inputs
from package_continuous_colab import verify_config_members
from import_references import run as verify_refs

NEW=set(SOURCES)|{PIN,'scripts/package_concurrent_colab.py','scripts/run_concurrent_colab.py','notebooks/18_concurrent_benchmarks.ipynb'}
EXPECTED=281

def member_names():
    names=set(read(ROOT/PIN)['bundle_members_sha256'])|NEW
    require(len(names)==EXPECTED,'unexpected dependency count');return names

def verify_members(files):
    require(set(files)==member_names(),'bundle dependency closure')
    for name,digest in files.items():
        p=ROOT/name
        require(p.is_file() and not p.is_symlink() and ROOT in p.resolve().parents and not any(x.startswith('.') for x in Path(name).parts),'unsafe/missing '+name)
        require(file_sha(p)==digest,'bundle hash '+name)
    verify_config_members(files)
    pins=inputs(ARTIFACTS)
    require(all(files.get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in pins.items()),'frozen artifact dependency')
    require(files.get(MERGES.relative_to(ROOT).as_posix())==MERGES_SHA,'real tokenizer dependency')
    generation=ARTIFACTS/'trained/generation.json';manifest=read(ARTIFACTS/'manifest.json')
    require(files.get(generation.relative_to(ROOT).as_posix())==manifest['models']['trained']['files']['generation.json'],'frozen generation dependency')
    print(f'PASS: {len(files)} bundle members and required frozen dependencies')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'new output outside repo required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    require(head.startswith('daaf2b9') and branch=='feature/concurrent-benchmarks','expected PR33 merge and F09-T04 branch')
    prior();verify_refs(verify_only=True);names=member_names();files={}
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents,'unsafe/missing '+n);files[n]=file_sha(f)
    verify_members(files);manifest=dict(schema_version=1,task='F09-T04',git_head=head,branch=branch,files=files)
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in files.items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:
        require(z.testzip() is None and set(z.namelist())==names|{'COLAB_BUNDLE_MANIFEST.json'} and all(sha(z.read(n))==h for n,h in files.items()),'archive closure')
    print(f'PASS: {len(names)} files, inherited pins and full dependency closure; {out}')
if __name__=='__main__':main()
