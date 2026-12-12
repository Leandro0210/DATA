"""Bundle only export dependencies, selected checkpoint and final test data."""
import argparse, json, subprocess, zipfile
from pathlib import Path
from export_inference import ROOT,REF,DATA,CKPT,CKPT_SHA,DATA_SHA,check_refs,verify_data,require,sha,file_sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    require(ROOT not in out.parents and not out.exists(),'new output outside repo required')
    check_refs();verify_data(DATA);require(file_sha(CKPT)==CKPT_SHA,'checkpoint hash mismatch')
    files=['scripts/export_inference.py','scripts/package_inference_colab.py','scripts/training_data.py','tests/training/test_inference_export.py','notebooks/05_inference_export.ipynb','configs/inference_scaling.json','docs/evidence/F02_T05_export_reported.json','docs/F03_T03_INFERENCE_EXPORT.md','docs/evidence/F03_T02_colab/run/losses.csv']
    files += [(p.relative_to(ROOT)).as_posix() for p in [REF/'model.py',REF/'export.py',CKPT,*[DATA/n for n in ('manifest.json','merges.tsv','ATTRIBUTION.txt','test.bin','test.offsets.tsv')]]]
    manifest={'schema_version':1,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'git_dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),'dataset_sha256':DATA_SHA,'checkpoint_sha256':CKPT_SHA,'files':{}}
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in sorted(files):
            b=(ROOT/n).read_bytes();manifest['files'][n]=sha(b);z.writestr(n,b)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None,'ZIP CRC')
    print(f'PASS: {len(files)} files; selected checkpoint and final test data verified');print(out)
if __name__=='__main__':main()
