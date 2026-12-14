"""Bundle F10-T01 with explicit inherited and new dependency closure."""
import argparse,json,subprocess,zipfile
from pathlib import Path
from benchmark_unified import ROOT,PIN,SOURCES,prior,read,ARTIFACTS,require,file_sha,sha,controls
from verify_generation import MERGES,MERGES_SHA
from import_references import run as verify_refs
NEW=set(SOURCES)|{PIN,'scripts/package_unified_colab.py','scripts/run_unified_colab.py','notebooks/19_unified_benchmark.ipynb'}
EXPECTED=290

def member_names():
    names=set(read(ROOT/PIN)['bundle_members_sha256'])|NEW
    require(len(names)==EXPECTED,'dependency count');return names

def verify_members(files):
    require(set(files)==member_names(),'bundle dependency closure')
    for n,h in files.items():
        p=ROOT/n;require(p.is_file() and not p.is_symlink() and ROOT in p.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);require(file_sha(p)==h,'hash '+n)
    pins=controls('formal')['artifact_sha256'];require(all(files.get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in pins.items()),'frozen input dependency');require(files.get(MERGES.relative_to(ROOT).as_posix())==MERGES_SHA,'real BPE dependency')
    require({'scripts/export_inference.py','scripts/torch_fp32_reference.py','scripts/torch_unified_worker.py',PIN}<=set(files),'Torch runtime dependency');print(f'PASS: {len(files)} bundle members and frozen model/runtime dependencies')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'new output outside repo')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();require(head.startswith('44985e8') and branch=='feature/unified-inference-benchmark','expected PR34 merge and F10-T01 branch')
    prior();verify_refs(verify_only=True);names=member_names();files={n:file_sha(ROOT/n) for n in sorted(names)};verify_members(files);m=dict(schema_version=1,task='F10-T01',git_head=head,branch=branch,files=files);out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in files.items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(m,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None and set(z.namelist())==names|{'COLAB_BUNDLE_MANIFEST.json'} and all(sha(z.read(n))==h for n,h in files.items()),'archive closure')
    print(f'PASS: {len(names)} files, complete frozen dependency closure; {out}')
if __name__=='__main__':main()
