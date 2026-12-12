"""Audit archived F06-T04 reports and FP32 traces without CUDA or new measurements."""
import argparse
import contextlib
import io
import json
import re
import zipfile
from benchmark_cuda_inference import ROOT, ARTIFACTS, audit, print_summary, sources, sha, require
from import_references import blob_id

E = ROOT / 'docs/evidence'
COMMANDS = ('gpu','nvidia_smi','lscpu','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','smoke','smoke_audit','formal','formal_audit','nvidia_smi_after')

def verify(allow_missing_course=False):
    pin=json.loads((E/'F06_T04_validation.json').read_text(encoding='utf-8'))
    archive=E/'F06_T04_ColabEvidence.zip'
    require(sha(archive.read_bytes())==pin['evidence_zip_sha256'],'original evidence ZIP')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(pin['evidence_members_sha256']),'archive integrity')
        raw={n:z.read(n) for n in z.namelist()}
    require({n:sha(v) for n,v in raw.items()}==pin['evidence_members_sha256'],'evidence member hashes')
    m=json.loads(raw['COLAB_BUNDLE_MANIFEST.json']); s=json.loads(raw['run_status.json'])
    require(m['task']==s['task']==pin['task']=='F06-T04' and m['git_head']==pin['base_commit'] and m['branch']=='feature/cuda-naive-benchmarks','base identity')
    require(sha(raw['COLAB_BUNDLE_MANIFEST.json'])==s['bundle_manifest_sha256'] and m['files']==pin['bundle_members_sha256'] and len(m['files'])==170,'bundle manifest')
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
    print(f'PASS: {exact+norm}/170 bundle members ({exact} raw, {norm} newline-equivalent); {len(missing)} course files missing')
    require(not missing or allow_missing_course,'missing course files')
    require(s['status']=='pass' and tuple(x['name'] for x in s['commands'])==COMMANDS and all(x['exit_code']==0 for x in s['commands']),'runner status')
    require(raw['gpu.txt'].decode().strip()==pin['gpu']=='Tesla T4, 7.5, 15360 MiB, 580.82.07','GPU identity')
    require('V13.0.88' in raw['nvcc.txt'].decode() and '13.3.0' in raw['gcc.txt'].decode(),'toolchain')
    cmd={x['name']:x['argv'] for x in s['commands']};require(all(x in cmd['configure'] for x in ('-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_BUILD_TYPE=Release')),'build options')
    cache=raw['CMakeCache.txt'].decode();require(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75','USE_CUDA:BOOL=ON','REQUIRE_COURSE_REFERENCE:BOOL=ON')),'build cache')
    cc=json.loads(raw['compile_commands.json']);
    for name in ('cuda_ops.cu','cuda_attention.cu','cuda_transformer.cu'):
        entries=[x['command'] for x in cc if x['file'].endswith('/'+name)]
        require(len(entries)==1 and all(x in entries[0] for x in ('nvcc','sm_75','--fmad=false','-O3')),'compile flags '+name)
    require(any(x['file'].endswith('/cuda_benchmark.cpp') for x in cc),'benchmark compiled')
    require('100% tests passed, 0 tests failed out of 17' in raw['ctest.txt'].decode(),'CTest')
    require(re.search(r'Ran 64 tests in .*?\n\nOK\s*$',raw['python.txt'].decode()) is not None,'Python tests')
    require(sources()==pin['source_sha256_lf'] and len(sources())==49,'49 source hashes')
    print('PASS: T4 SM75 Release FP32, 16 successful commands, 17 CTest, 64 Python')
    for mode,counts in [('smoke',(16,8,122880,40960)),('formal',(200,40,8110080,675840))]:
        name=f'F06_T04_{mode}_colab.json';r=json.loads(raw[name]);cap=raw[f'F06_T04_{mode}_logits.f32']
        require(json.loads((E/name).read_text(encoding='utf-8'))==r,'report copy')
        require(r['mode']==mode and r['artifact_sha256']==pin['artifact_sha256'][mode] and r['executable_sha256']==pin['executable_sha256'],'report identity')
        require((r['measured_runs'],r['warmup_runs'],r['logits_verified'],len(cap)//4)==counts,'expected counts')
        env=r['environment'];require(env['platform']==s['platform'] and env['python']==s['python'] and env['logical_cpus']==env['affinity_cpus']==2 and env['cgroup_cpu_max']=='max 100000','host environment')
        audit(r,cap,ARTIFACTS)
        text=io.StringIO()
        with contextlib.redirect_stdout(text):print_summary(r)
        for log in (mode,mode+'_audit'):require(raw[log+'.txt'].decode().rstrip().endswith(text.getvalue().rstrip()),'printed summary '+log)
        print(f'PASS: {mode}: {counts[0]} measured + {counts[1]} warmup, {counts[2]} runner-checked logits, {counts[3]} captured FP32 values; statistics exact')
    print('F06-T04 validation complete')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-course',action='store_true');verify(p.parse_args().allow_missing_course)
