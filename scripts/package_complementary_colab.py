"""Bundle F10-T03B with frozen source, weights and train corpus dependency closure."""
import argparse,json,subprocess,zipfile
from pathlib import Path
from benchmark_complementary import ROOT,PIN,HEAD,BRANCH,BPE_REFERENCE,UNIFIED,NEW,member_names,prior,matches,require,read,file_sha,sha,verify_train,DATA,CORPUS_PIN,MERGES,MERGES_SHA,verify_refs
from benchmark_unified import ARTIFACTS,controls
EXPECTED=321
EXTRA_PINS={BPE_REFERENCE:'908903032d75ab4d175c7ac1bbc37942af707ea7a99137ab1de05fca60f49d22',CORPUS_PIN.relative_to(ROOT).as_posix():'751d6ea0d57ba2d581f1146c33664ff2bdbaba2f62da46a52a4eecf7aa4aa9e8',UNIFIED:'8806b12184d4e95a9d070d87f663b1e87e7aae83692fcbdc8ea722dd59e911d3'}
def verify_members(files):
    require(len(member_names())==EXPECTED and set(files)==member_names(),'bundle dependency closure')
    for n,h in files.items():
        p=ROOT/n;require(p.is_file() and not p.is_symlink() and ROOT in p.resolve().parents and not any(x.startswith('.') for x in Path(n).parts),'unsafe/missing '+n);require(file_sha(p)==h,'hash '+n)
    for n,h in EXTRA_PINS.items():require(matches((ROOT/n).read_bytes(),h,n.endswith('.json')),'extra frozen pin '+n)
    m=verify_train(DATA,CORPUS_PIN);require(all(files[(DATA/n).relative_to(ROOT).as_posix()]==m['files'][n] for n in ('train.txt','train.offsets.tsv')),'train dependency')
    require(files[MERGES.relative_to(ROOT).as_posix()]==MERGES_SHA,'BPE pin')
    require(all(files.get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in controls('formal')['artifact_sha256'].items()),'frozen model pins')
    print(f'PASS: {len(files)} members, frozen train corpus, tokenizer and prior reference evidence',flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'new output outside repo')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();require(head.startswith(HEAD) and branch==BRANCH,'expected PR37 merge and F10-T03B branch')
    prior();verify_refs(verify_only=True);names=member_names();files={n:file_sha(ROOT/n) for n in sorted(names)};verify_members(files);m=dict(schema_version=1,task='F10-T03B',git_head=head,branch=branch,files=files);out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,h in files.items():
            raw=(ROOT/n).read_bytes();require(sha(raw)==h,'changed '+n);z.writestr(n,raw)
        z.writestr('COLAB_BUNDLE_MANIFEST.json',json.dumps(m,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:require(z.testzip() is None and set(z.namelist())==names|{'COLAB_BUNDLE_MANIFEST.json'} and all(sha(z.read(n))==h for n,h in files.items()),'archive closure')
    print(f'PASS: {len(names)} files, complete frozen dependency closure; {out}')
if __name__=='__main__':main()
