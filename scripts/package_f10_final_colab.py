"""Strict continuation of the accepted F10-T04B.1 closure, with explicit supersession."""
import argparse,json,subprocess,zipfile
from pathlib import Path
from package_f10_profile_colab import ROOT,sha,canon,safe,read_exact,require
TASK='F10-T04B-final'; BRANCH='feature/f10-final-coverage'; MANIFEST='COLAB_BUNDLE_MANIFEST.json'
BASE='7e715bff06137dc9542cd10168d94a6bd72d0419'
PIN='docs/evidence/F10_T04B1_validation.json'
PIN_SHA='bfa3c89e763a0631576fa04ec28c2395ada3f2e8ee834c19d7c0f50f4d1f1f35'
DOC='docs/F10_T04B1_PROFILING.md'; DOC_SHA='4a3350b34ac79b931375de1c0378fa2d581688be7c2a4cfbc45cf2f9a0799206'
EVIDENCE='docs/evidence/DATA_F10_T04B1_ColabEvidence.zip'; EVIDENCE_SHA='2797a759994159dcb9e9af4d3903eac0136275f2a1de918372639dd658c85d58'
DATA='data/processed/football_small_v1/'
NEW={PIN,EVIDENCE,'cmake/F10_T04BFinal.cmake','src/tokenizer/f10_encode_append.cuh','src/inference/f10_kernel_events.cpp','scripts/package_f10_final_colab.py','scripts/run_f10_final_colab.py','scripts/benchmark_f10_final.py','tests/unit/test_f10_final.py','docs/F10_T04B_FINAL.md'}|{DATA+s+x for s in ('val','test') for x in ('.txt','.offsets.tsv')}
def prior(root):
    p=json.loads((root/PIN).read_text(encoding='utf-8'));require(p['status']=='PASS' and sha(canon(p))==PIN_SHA,'B1 acceptance pin');m=p['bundle_members_sha256'];require(len(m)==330 and DOC in m and not set(m)&NEW,'B1 closure');return m

def all_pins(root):
    m=prior(root);d=json.loads((root/DATA/'manifest.json').read_text(encoding='utf-8'))['files'];p=dict(m);p[DOC]=DOC_SHA;p[EVIDENCE]=EVIDENCE_SHA
    for n in NEW:
        if n.startswith(DATA):p[n]=d[n.removeprefix(DATA)]
    return p

def verify(root,m):
    pins=all_pins(root);f=m['files'];require(m['task']==TASK and m['branch']==BRANCH and m['schema_version']==1 and len(m['git_head'])==40,'bundle identity');require(set(f)==set(pins)|NEW and all(f[n]==h for n,h in pins.items()),'exact closure');require(m['superseded']=={DOC:{'before':prior(root)[DOC],'after':DOC_SHA}},'supersession');
    for n,h in f.items():
        require(safe(n),'unsafe member');p=root/n;require(p.is_file() and not p.is_symlink() and root in p.resolve().parents and sha(p.read_bytes())==h,'bundle bytes '+n)
    return len(f)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'fresh output outside repo')
    git=lambda *x:subprocess.check_output(['git',*x],cwd=ROOT,text=True).strip()
    head=git('rev-parse','HEAD');require(git('branch','--show-current')==BRANCH,'wrong branch');require(subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT).returncode==0,'base not descended from PR39');require(head!=BASE and head==git('rev-parse','origin/main'),'branch must start from current origin/main with B1 merged');require(sha(canon(json.loads(git('show','HEAD:'+PIN))))==PIN_SHA,'B1 acceptance not committed in base')
    pins=all_pins(ROOT);old=prior(ROOT);files={};eq=0;out.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n in sorted(set(pins)|NEW):
                if n in pins:raw,normal=read_exact(ROOT,n,pins[n]);eq+=int(normal)
                else:require(safe(n),'unsafe path');raw=(ROOT/n).read_bytes()
                files[n]=sha(raw);z.writestr(n,raw)
            m=dict(schema_version=1,task=TASK,branch=BRANCH,git_head=head,files=files,superseded={DOC:{'before':old[DOC],'after':DOC_SHA}});z.writestr(MANIFEST,json.dumps(m,indent=2)+'\n')
        with zipfile.ZipFile(out) as z:
            require(z.testzip() is None and len(z.namelist())==len(files)+1 and set(z.namelist())==set(files)|{MANIFEST},'archive closure');require(all(sha(z.read(n))==h for n,h in files.items()),'archive hashes')
    except Exception:out.unlink(missing_ok=True);raise
    print(f'PASS: 329/330 prior members exact; 1 documented supersession; {eq} newline reconstructions; {len(files)} total files: {out}')
if __name__=='__main__':main()
