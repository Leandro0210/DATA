"""Audit archived F07-T04 reports and FP32 traces without CUDA or new measurements."""
import argparse
import contextlib
import io
import json
import re
import zipfile
import tempfile
from pathlib import Path
from audit_cuda_opt_profile import audit as audit_profile
from benchmark_cuda_opt_inference import controls
from benchmark_cuda_opt_inference import ROOT, ARTIFACTS, audit, print_summary, sources, sha, require
from import_references import blob_id

E = ROOT / 'docs/evidence'
COMMANDS = ('gpu','nvidia_smi','lscpu','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','smoke','smoke_audit','formal','formal_audit','nsys_version','profile_naive','export_naive','audit_profile_naive','profile_opt','export_opt','audit_profile_opt','nvidia_smi_after')

def verify(allow_missing_course=False):
    pin=json.loads((E/'F07_T04_validation.json').read_text(encoding='utf-8'))
    archive=E/'F07_T04_ColabEvidence.zip'
    require(sha(archive.read_bytes())==pin['evidence_zip_sha256'],'original evidence ZIP')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(pin['evidence_members_sha256']),'archive integrity')
        raw={n:z.read(n) for n in z.namelist()}
    require({n:sha(v) for n,v in raw.items()}==pin['evidence_members_sha256'],'evidence member hashes')
    m=json.loads(raw['COLAB_BUNDLE_MANIFEST.json']); s=json.loads(raw['run_status.json'])
    require(m['task']==s['task']==pin['task']=='F07-T04' and m['git_head']==pin['base_commit'] and m['branch']=='feature/cuda-optimized-benchmarks','base identity')
    require(sha(raw['COLAB_BUNDLE_MANIFEST.json'])==s['bundle_manifest_sha256'] and m['files']==pin['bundle_members_sha256'] and len(m['files'])==214,'bundle manifest')
    course=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))['files']; exact=norm=0;missing=[]
    for n,h in m['files'].items():
        p=ROOT/n;require(ROOT in p.resolve().parents,'bundle path')
        if n.startswith('reference/upstream/'):
            key=n.removeprefix('reference/upstream/');require(key in course,'course path')
            if not p.exists() and allow_missing_course:missing.append(n);continue
            v=p.read_bytes();require(blob_id(v)==course[key] and sha(v)==h,'course '+n);exact+=1;continue
        v=p.read_bytes()
        if sha(v)==h:exact+=1;continue
        require(not n.startswith('artifacts/') and b'\x00' not in v,'binary drift '+n)
        lf=v.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'bundle drift '+n);norm+=1
    print(f'PASS: {exact+norm}/214 bundle members ({exact} raw, {norm} newline-equivalent); {len(missing)} course files missing')
    require(not missing or allow_missing_course,'missing course files')
    require(s['status']=='pass' and tuple(x['name'] for x in s['commands'])==COMMANDS and all(x['exit_code']==0 for x in s['commands']),'runner status')
    require(raw['gpu.txt'].decode().strip()==pin['gpu']=='Tesla T4, 7.5, 15360 MiB, 580.82.07','GPU identity')
    require('V13.0.88' in raw['nvcc.txt'].decode() and '13.3.0' in raw['gcc.txt'].decode(),'toolchain')
    cmd={x['name']:x['argv'] for x in s['commands']};require(all(x in cmd['configure'] for x in ('-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_BUILD_TYPE=Release')),'build options')
    cache=raw['CMakeCache.txt'].decode();require(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75','USE_CUDA:BOOL=ON','REQUIRE_COURSE_REFERENCE:BOOL=ON')),'build cache')
    cc=json.loads(raw['compile_commands.json']);
    for name in ('cuda_ops.cu','cuda_attention.cu','cuda_transformer.cu','cuda_linear_opt.cu','cuda_norm_attention_opt.cu','cuda_transformer_opt.cu'):
        entries=[x['command'] for x in cc if x['file'].endswith('/'+name)]
        require(len(entries)==1 and all(x in entries[0] for x in ('nvcc','sm_75','--fmad=false','-O3')),'compile flags '+name)
    require(any(x['file'].endswith('/cuda_opt_benchmark.cpp') for x in cc),'benchmark compiled')
    require('100% tests passed, 0 tests failed out of 20' in raw['ctest.txt'].decode(),'CTest')
    require(re.search(r'Ran 90 tests in .*?\n\nOK\s*$',raw['python.txt'].decode()) is not None,'Python tests')
    require(sources()==pin['source_sha256_lf'] and len(sources())==64,'64 source hashes')
    print('PASS: T4 SM75 Release FP32, 23 successful commands, 20 CTest, 90 Python')
    for mode,counts in [('smoke',(20,10,153600,51200)),('formal',(250,50,10137600,844800))]:
        name=f'F07_T04_{mode}_colab.json';r=json.loads(raw[name]);cap=raw[f'F07_T04_{mode}_logits.f32']
        require(json.loads((E/name).read_text(encoding='utf-8'))==r,'report copy')
        require(r['mode']==mode and r['artifact_sha256']==pin['artifact_sha256'][mode] and r['executable_sha256']==pin['executable_sha256'],'report identity')
        require((r['measured_runs'],r['warmup_runs'],r['logits_verified'],len(cap)//4)==counts,'expected counts')
        env=r['environment'];require(env['platform']==s['platform'] and env['python']==s['python'] and env['logical_cpus']==env['affinity_cpus']==2 and env['cgroup_cpu_max']=='max 100000','host environment')
        audit(r,cap,ARTIFACTS)
        text=io.StringIO()
        with contextlib.redirect_stdout(text):print_summary(r)
        for log in (mode,mode+'_audit'):require(raw[log+'.txt'].decode().rstrip().endswith(text.getvalue().rstrip()),'printed summary '+log)
        print(f'PASS: {mode}: {counts[0]} measured + {counts[1]} warmup, {counts[2]} runner-checked logits, {counts[3]} captured FP32 values; statistics exact')
    prof=s['profiling']; require(s['benchmark_status']==prof['status']=='pass' and set(prof['backends'])=={'naive','opt'},'profile status')
    require(prof['prompt']==64 and prof['decode_steps']==32 and prof['token_ids']==controls(ARTIFACTS,False)['token_ids'][:96],'profile workload')
    require(prof['executable_sha256']==pin['profile_executable_sha256'],'profile executable recorded hash')
    require('2025.3.1.0' in raw['nsys_version.txt'].decode(),'Nsight version')
    require(any(x['file'].endswith('/cuda_opt_profile.cpp') for x in cc),'profile compiled')
    for backend in ('naive','opt'):
        prefix='profile_'+backend; record=prof['backends'][backend]
        require(all(sha(raw[prefix+ext])==record[k] for ext,k in (('.nsys-rep','report_sha256'),('.sqlite','sqlite_sha256'),('.json','summary_sha256'))),'profile digests '+backend)
        require('PASS: prefill=64 decode=32 position=96' in raw[prefix+'.txt'].decode(),'profile completion')
        require(all(x in cmd[prefix] for x in ('--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',backend,'64')) and cmd[prefix][-96:]==list(map(str,prof['token_ids'])),'profile command')
        expected=json.loads(raw[prefix+'.json']);require(expected==record['phases']==pin['profiles'][backend]==json.loads((E/('F07_T04_'+prefix+'.json')).read_text(encoding='utf-8')),'profile summary identity')
        require(json.loads(raw['audit_profile_'+backend+'.txt'])==expected,'profile audit log')
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'trace.sqlite';db.write_bytes(raw[prefix+'.sqlite']);actual=audit_profile(db)
        require(actual==expected,'SQLite recomputation '+backend)
        print(f"PASS: {backend} Nsight SQLite phases independently recomputed; decode malloc/free={actual['decode']['malloc_calls']}/{actual['decode']['free_calls']}, kernels={actual['decode']['kernel_calls']}, sync={actual['decode']['sync_calls']}")
    require(all(prof['backends']['opt']['phases'][phase][key]==0 for phase in ('prefill','decode') for key in ('malloc_calls','free_calls')),'optimized phase allocations')
    print('F07-T04 validation complete')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-course',action='store_true');verify(p.parse_args().allow_missing_course)
