"""Audit frozen sampling reports; no Windows evidence is synthesized."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from verify_sampling import ROOT, ARTIFACTS, SOURCES, MODES, vectors, probabilities, uniforms, select, inputs, require, file_sha

LINUX_SHA = "5d89bffb577e1540409587cee7dc022a66bff8e6f3615e9d955172423646b2af"
LOG_SHA = "8ece0ad52efe8cfd6ca7bd40e1d3567b399d662be13b5d059759d96ec63053b9"

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def lf_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def audit(report, expected, sources, artifacts, system):
    require(report['schema_version']==1 and report['task']=='F08-T01', 'report identity')
    require(report['platform'].startswith(system), 'platform mismatch')
    require(report['source_sha256_lf']==sources, 'source hash mismatch')
    require(report['artifact_sha256']==artifacts, 'artifact hash mismatch')
    require(re.fullmatch('[0-9a-f]{64}', report['executable_sha256']) is not None, 'executable digest')
    require((report['seed'],report['samples_per_case'],report['vectors'],report['configurations'],report['probabilities_verified'],report['samples_verified'],report['invalid_cli_rejected'])==(1337,16,64,448,234429,7168,11), 'summary mismatch')
    rows=report['rows']
    require(len(rows)==len(expected)==448,'row count')
    errors=[]
    for row, ref in zip(rows,expected):
        require(set(row)==set(ref)|{'max_abs'}, 'row schema')
        require(all(row[k]==v for k,v in ref.items()), 'row reference mismatch: '+str(ref['case']))
        err=row['max_abs']
        require(isinstance(err,(int,float)) and math.isfinite(err) and 0<=err<1e-12,'row probability error')
        errors.append(err)
    require(sum(r['candidate_count'] for r in rows)==234429,'candidate total')
    require(max(errors)==report['max_abs'],'max error mismatch')
    print(f"PASS: {system}: 448 configurations, 234429 candidate counts summed, 7168 IDs independently regenerated; reported max abs={max(errors):.9g}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--linux-only',action='store_true',help='Partial audit; Windows report unavailable')
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--windows-report',type=Path,default=ROOT/'docs/evidence/F08_T01_sampling_windows.json')
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    a=p.parse_args()
    base=ROOT/'docs/evidence'
    linux_path=base/'F08_T01_sampling_linux.json'
    require(lf_sha(linux_path)==LINUX_SHA,'Linux report hash')
    require(lf_sha(base/'F08_T01_windows_terminal.txt')==LOG_SHA,'Windows terminal hash')
    linux=load(linux_path)
    sources={n:lf_sha(ROOT/n) for n in SOURCES}
    artifacts=inputs(a.artifacts)
    expected=[]
    for model,case,xs in vectors(a.artifacts):
        for t,k,p in MODES:
            d=probabilities(xs,t,k,p)
            ids=[d[0][0]]*16 if t==0 else [select(d,u) for u in uniforms(1337,16)]
            expected.append(dict(model=model,case=case,temperature=t,top_k=k,top_p=p,candidate_count=len(d),samples=ids))
    audit(linux,expected,sources,artifacts,'Linux')
    print('PASS: 7 source hashes, 10 frozen artifact hashes, Linux report and Windows terminal pins')
    if a.linux_only:
        print('PARTIAL: Windows JSON not audited; run without --linux-only on Windows before commit')
        return
    windows=load(a.windows_report)
    audit(windows,expected,sources,artifacts,'Windows')
    require(windows['max_abs']==0,'Windows report differs from terminal')
    exe=a.build_dir/'data_sampling_probe.exe'
    require(file_sha(exe)==windows['executable_sha256'],'Windows executable hash mismatch')
    print('PASS: Windows executable hash and reported zero max error match')
    print('F08-T01 validation complete (raw probabilities not archived; rerun verify_sampling.py to recompute errors)')

if __name__=='__main__':main()
