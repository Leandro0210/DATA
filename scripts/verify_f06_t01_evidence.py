"""Audit archived T4 evidence and frozen inputs without CUDA or rerunning GPU kernels."""
import argparse
import json
import math
import re
import zipfile
from pathlib import Path
from verify_cuda_ops import ROOT, ARTIFACTS, SOURCES, GPU_STAGES, frozen, require, sha, file_sha
from verify_cpu_ops import compare
from import_references import blob_id

EVIDENCE = ROOT / 'docs/evidence'
PIN = EVIDENCE / 'F06_T01_validation.json'
ARCHIVE = EVIDENCE / 'F06_T01_ColabEvidence.zip'
REPORT = EVIDENCE / 'F06_T01_cuda_ops_colab.json'
COMMANDS = ('gpu','nvidia_smi','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','verify','memcheck','racecheck','initcheck','memcheck_trained')

def audit(allow_missing_course=False):
    pin=json.loads(PIN.read_text(encoding='utf-8'))
    require(file_sha(ARCHIVE)==pin['evidence_zip_sha256'],'evidence archive digest')
    with zipfile.ZipFile(ARCHIVE) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'archive CRC/duplicates')
        require(set(z.namelist())==set(pin['evidence_members_sha256']),'archive member set')
        raw={n:z.read(n) for n in z.namelist()}
    for n,b in raw.items():require(sha(b)==pin['evidence_members_sha256'][n],f'evidence member {n}')
    manifest=json.loads(raw['COLAB_BUNDLE_MANIFEST.json']); status=json.loads(raw['run_status.json']); report=json.loads(raw['F06_T01_cuda_ops_colab.json'])
    require(sha(raw['COLAB_BUNDLE_MANIFEST.json'])==status['bundle_manifest_sha256'],'bundle manifest digest')
    require(json.loads(REPORT.read_text(encoding='utf-8'))==report,'report copy')
    require(manifest['task']==status['task']=='F06-T01' and manifest['git_head']==pin['base_commit'] and manifest['branch']=='feature/cuda-basic-operations','base identity')
    require(len(manifest['files'])==134 and manifest['files']==pin['bundle_members_sha256'],'bundle member manifest')
    course=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))['files']
    missing=[]; exact=0; newline=0
    for n,h in manifest['files'].items():
        f=ROOT/n
        require(ROOT in f.resolve().parents,'bundle path')
        if n.startswith('reference/upstream/'):
            name=n.removeprefix('reference/upstream/');require(name in course,'course member')
            if not f.exists() and allow_missing_course:missing.append(n);continue
            b=f.read_bytes();require(blob_id(b)==course[name] and sha(b)==h,f'course {n}');exact+=1;continue
        b=f.read_bytes()
        if sha(b)==h:exact+=1;continue
        require(not n.startswith('artifacts/') and b'\x00' not in b,f'binary digest {n}')
        lf=b.replace(b'\r\n',b'\n')
        require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),f'bundle digest {n}');newline+=1
    print(f'PASS: {exact+newline}/134 bundle members ({exact} raw, {newline} newline-equivalent); {len(missing)} course files missing')
    require(not missing or allow_missing_course,'missing course files')
    fixture=frozen(ARTIFACTS)
    require(set(report['source_sha256_lf'])==set(SOURCES),'source set')
    for n,h in report['source_sha256_lf'].items():require(sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n'))==h,f'source {n}')
    require(report['fixture_sha256']==pin['fixture_sha256'] and report['input_manifest_sha256']==fixture['input_manifest_sha256'] and report['weights_sha256']==fixture['weights_sha256'],'frozen inputs')
    require(report['atol']==fixture['atol']==.001 and report['rtol']==fixture['rtol']==.0001,'tolerance')
    require(report['weight_roundtrip_verified_models']==3 and report['invalid_cli_rejected']==5,'checks')
    require(status['status']=='pass' and tuple(c['name'] for c in status['commands'])==COMMANDS and all(c['exit_code']==0 for c in status['commands']),'runner status')
    require(status['platform']==report['platform'] and status['python']==report['python'],'runtime metadata')
    require(raw['gpu.txt'].decode().strip()==pin['gpu'],'GPU identity')
    cmds={c['name']:c['argv'] for c in status['commands']}
    require(all(x in cmds['configure'] for x in ('-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_BUILD_TYPE=Release')),'CUDA build flags')
    require('100% tests passed, 0 tests failed out of 15' in raw['ctest.txt'].decode() and 'inference.cuda_operations' in raw['ctest.txt'].decode(),'CTest')
    require(re.search(r'Ran 51 tests in .*?\n\nOK\s*$',raw['python.txt'].decode()) is not None,'Python tests')
    for tool in ('memcheck','racecheck','initcheck'):
        require(cmds[tool][:5]==['compute-sanitizer','--tool',tool,'--error-exitcode','91'] and cmds[tool][-1].endswith('/test_cuda_ops'),f'{tool} command')
        log=raw[tool+'.txt'].decode();require('PASS: buffer ownership, 9 shape/width cases, 7 GPU primitives' in log,f'{tool} test')
        summary='RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors'
        require(summary in log,f'{tool} summary')
    require(cmds['memcheck_trained'][:5]==['compute-sanitizer','--tool','memcheck','--error-exitcode','91'] and cmds['memcheck_trained'][5].endswith('/data_cuda_ops_probe') and cmds['memcheck_trained'][6].endswith('/trained/weights.bin'),'real memcheck command')
    print('PASS: T4 SM75 Release, 15 successful commands, 15 CTest, 51 Python, synthetic sanitizers')
    require(len(report['cases'])==len(fixture['cases'])==6,'case count')
    count=0;stages=0;maxima={'pytorch':0.,'cpu':0.};fractions={'pytorch':0.,'cpu':0.}
    for c,f in zip(report['cases'],fixture['cases']):
        require(c['model']==f['model'] and c['tokens']==f['tokens'] and c['repeat_exact'] is True,'case identity/repeat')
        require(set(c['stages'])==set(GPU_STAGES),'stage set')
        for s,v in c['stages'].items():
            n=math.prod(f['stages'][s]['shape']);count+=n;stages+=1
            require(set(v)=={'pytorch','cpu'},'comparison set')
            for k,m in v.items():
                require(m['values']==n,'shape/count')
                a,b,t=(m[x] for x in ('max_abs','rmse','max_tolerance_fraction'))
                require(all(math.isfinite(x) and x>=0 for x in (a,b,t)) and b<=a+1e-15 and b+1e-15>=a/math.sqrt(n) and t<=1,'metric bounds')
                maxima[k]=max(maxima[k],a);fractions[k]=max(fractions[k],t)
                if k=='pytorch':
                    limit=.001+.0001*max(map(abs,f['stages'][s]['values']))
                    require(a<=limit and t+1e-12>=a/limit and t<=a/.001+1e-12,'reference tolerance bounds')
    require(count==report['values_verified']==97920 and stages==report['stages_verified']==90,'totals')
    require(maxima==pin['max_abs'] and fractions==pin['max_tolerance_fraction'] and maxima['pytorch']==report['max_abs_pytorch'] and maxima['cpu']==report['max_abs_cpu'],'max metrics')
    print(f'PASS: 90 GPU stages, 97920 values per comparison, max abs PyTorch={maxima["pytorch"]:.9g}, CPU={maxima["cpu"]:.9g}')
    log=raw['memcheck_trained.txt'].decode().splitlines();require(log[-1]=='========= ERROR SUMMARY: 0 errors','real memcheck summary')
    actual=json.loads(next(line for line in log if line.startswith('{'))); f=fixture['cases'][1];c=report['cases'][1]
    require(f['model']=='trained' and list(map(str,f['tokens']))==cmds['memcheck_trained'][7:] and set(actual)==set(GPU_STAGES),'real trace identity')
    count=0
    for s in GPU_STAGES:
        stats=compare(actual[s],f['stages'][s],.001,.0001)
        require(stats==c['stages'][s]['pytorch'],f'raw GPU stage metrics {s}');count+=stats['values']
    require(count==53248,'raw values count')
    print('PASS: independently recomputed 53248 captured trained GPU values vs PyTorch; memcheck 0 errors')
    if missing:print('LIMITATION: local audit lacks course bytes; strict audit required on original computer')
    print('F06-T01 validation complete' if not missing else 'F06-T01 local audit complete (course bytes pending)')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-course',action='store_true',help='local reconstruction only; never use for merge gate');a=p.parse_args();audit(a.allow_missing_course)
