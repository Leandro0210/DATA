"""Create F09-T03 bundle with all inherited and new runtime dependencies."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from verify_continuous import ROOT, PIN, SOURCES, prior, inputs, ARTIFACTS, MERGES, MERGES_SHA, MODELS, require, file_sha, sha
from import_references import run as verify_refs
NEW=set(SOURCES)|{PIN,'scripts/package_continuous_colab.py','scripts/run_continuous_colab.py','notebooks/17_continuous_batching.ipynb'}

def diagnostic_config_pins():
    """All per-model configs must match the independently frozen F03 manifest.

    Caller first verifies that manifest via inputs(ARTIFACTS). The earlier
    inputs() list pins weights and references, not these separate configs.
    """
    manifest=json.loads((ARTIFACTS/'manifest.json').read_text(encoding='utf-8'))
    pins={}
    for model in MODELS:
        entry=manifest['models'][model]
        path=ARTIFACTS/model/'config.json'
        name=path.relative_to(ROOT).as_posix()
        expected=entry['files']['config.json']
        require(path.is_file(),'missing diagnostic config: '+name)
        require(file_sha(path)==expected,'frozen diagnostic config hash: '+name)
        require(json.loads(path.read_text(encoding='utf-8'))==entry['config'],'diagnostic config values: '+name)
        pins[name]=expected
    return pins


def verify_config_members(files):
    pins=diagnostic_config_pins()
    require(all(files.get(n)==h for n,h in pins.items()),'bundle missing or wrong diagnostic config pin')
    print(f'PASS: {len(pins)}/{len(pins)} frozen diagnostic configs in bundle')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'new output outside repo required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();require(head.startswith('ad8da67') and branch=='feature/continuous-batching','expected PR32 merge and F09-T03 branch')
    prior();inputs(ARTIFACTS);require(file_sha(MERGES)==MERGES_SHA,'real tokenizer pin');verify_refs(verify_only=True)
    old=json.loads((ROOT/PIN).read_text(encoding='utf-8'))['bundle_members_sha256'];names=set(old)|NEW|set(diagnostic_config_pins())
    manifest=dict(schema_version=1,task='F09-T03',git_head=head,branch=branch,files={})
    for n in sorted(names):
        f=ROOT/n;require(f.is_file() and not f.is_symlink() and ROOT in f.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);manifest['files'][n]=file_sha(f)
    verify_config_members(manifest['files'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in manifest['files'].items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None and set(z.namelist())==names|{'COLAB_BUNDLE_MANIFEST.json'} and PIN in z.namelist(),'bundle closure')
    print(f'PASS: {len(names)} files, inherited pins, frozen real tokenizer and F09-T03 sources; {out}')
if __name__=='__main__':main()
