"""Rebuild the accepted 321-member closure byte-for-byte plus a small additive patch."""
import argparse, hashlib, json, subprocess, zipfile
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
HEAD='7e715bff06137dc9542cd10168d94a6bd72d0419'
BRANCH='feature/complementary-profiling'
PIN='docs/evidence/F10_T03B_validation.json'
PIN_SHA='b629ba06da68ee4025abb452d23cc2b4f48fb975c063c651e9df9c3ee147deb3'
NEW={PIN,'cmake/F10_T04B1Profile.cmake','src/inference/f10_profile.cpp','scripts/torch_f10_profile.py','scripts/package_f10_profile_colab.py','scripts/run_f10_profile_colab.py','scripts/audit_f10_profile.py','tests/unit/test_f10_profile.py','docs/F10_T04B1_PROFILING.md'}
MANIFEST='COLAB_BUNDLE_MANIFEST.json'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
def safe(n):
    p=PurePosixPath(n);return bool(n) and '\\' not in n and ':' not in n and not p.is_absolute() and p.as_posix()==n and all(x not in ('','.','..') for x in p.parts)
def prior(root):
    p=json.loads((root/PIN).read_text(encoding='utf-8'));require(sha(canon(p))==PIN_SHA,'prior validation pin changed');m=p['bundle_members_sha256'];require(len(m)==321 and all(safe(n) for n in m),'prior closure');return m
def read_exact(root,n,h):
    require(safe(n),'unsafe path '+n);p=root/n
    require(p.is_file() and not p.is_symlink() and root in p.resolve().parents,'missing or unsafe '+n)
    raw=p.read_bytes()
    if sha(raw)==h:return raw,False
    # Only text outside original model/data/reference trees may be normalized.
    require(not n.startswith(('artifacts/','reference/upstream/','models/','data/')),'exact binary/data pin '+n)
    try: raw.decode('utf-8')
    except UnicodeDecodeError: raise ValueError('binary drift '+n)
    lf=raw.replace(b'\r\n',b'\n')
    for candidate in (lf,lf.replace(b'\n',b'\r\n')):
        if sha(candidate)==h:return candidate,True
    raise ValueError('prior member drift '+n)
def verify(root,m):
    pins=prior(root);files=m['files'];require(m['task']=='F10-T04B.1' and m['schema_version']==1 and m['git_head']==HEAD and m['branch']==BRANCH,'bundle identity')
    require(set(files)==set(pins)|NEW and all(files[n]==h for n,h in pins.items()),'bundle closure')
    for n,h in files.items():
        require(safe(n),'unsafe member '+n);p=root/n;require(p.is_file() and not p.is_symlink() and root in p.resolve().parents and sha(p.read_bytes())==h,'bundle bytes '+n)
    return len(files)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();require(ROOT not in out.parents and not out.exists(),'new output outside repo')
    git=lambda *x: subprocess.check_output(['git',*x],cwd=ROOT,text=True).strip()
    require(git('rev-parse','HEAD')==HEAD and git('branch','--show-current')==BRANCH,'wrong base or branch')
    pins=prior(ROOT);require(not set(pins)&NEW,'unexpected prior overlap');files={};equiv=0
    out.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n in sorted(set(pins)|NEW):
                if n in pins: raw,eq=read_exact(ROOT,n,pins[n]);equiv+=int(eq)
                else: raw=(ROOT/n).read_bytes()
                files[n]=sha(raw);z.writestr(n,raw)
            m=dict(schema_version=1,task='F10-T04B.1',git_head=HEAD,branch=BRANCH,files=files);z.writestr(MANIFEST,json.dumps(m,indent=2)+'\n')
        with zipfile.ZipFile(out) as z:
            require(z.testzip() is None and len(z.namelist())==len(files)+1 and set(z.namelist())==set(files)|{MANIFEST},'archive closure')
            require(all(sha(z.read(n))==h for n,h in files.items()),'archive bytes')
    except Exception:
        out.unlink(missing_ok=True);raise
    print(f'PASS: 321/321 prior members reconstructed exactly ({321-equiv} raw, {equiv} newline-equivalent); {len(files)} total pinned files: {out}')
if __name__=='__main__':main()
