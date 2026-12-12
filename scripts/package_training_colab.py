"""Bundle the training pipeline, pinned model and train/val only; no test data."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile
from training_data import ROOT, DATA, PIN, load_data, require, sha
from import_references import run as verify_references

FILES=['scripts/training_data.py','scripts/train_transformer.py','scripts/import_references.py','scripts/package_training_colab.py','configs/training_base.json','tests/training/test_training_pipeline.py','notebooks/03_transformer_pipeline.ipynb','reference/upstream_manifest.json','docs/evidence/F02_T05_export_reported.json','docs/F03_T01_TRAINING.md']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'output must be new and outside repo')
    tr,va,h=load_data();verify_references(verify_only=True)
    pin=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))
    names=FILES+['reference/upstream/'+n for n in pin['files']]+[(DATA/n).relative_to(ROOT).as_posix() for n in ('manifest.json','merges.tsv','ATTRIBUTION.txt','train.bin','train.offsets.tsv','val.bin','val.offsets.tsv')]
    manifest={'schema_version':1,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'git_dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),'dataset_manifest_sha256':h,'files':{}}
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            b=(ROOT/name).read_bytes();manifest['files'][name]=sha(b);z.writestr(name,b)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z: require(z.testzip() is None,'ZIP CRC failure')
    print(f'PASS: {len(names)} files; train={len(tr.tokens)}, val={len(va.tokens)}; test excluded');print(out)
if __name__=='__main__':main()
