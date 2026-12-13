"""Audit F07-T01 archived GPU diagnostics, microbenchmark captures and statistics (no GPU required)."""
import argparse
import json
import re
import zipfile
from verify_cuda_linear_opt import ROOT, ARTIFACTS, SOURCES, GPU_STAGES, frozen, require, sha, file_sha
from verify_cpu_ops import compare, FIXTURE_SHA256
from benchmark_cuda_linear import BENCH_SOURCES, TIMING, audit, OPS, LENGTHS
from import_references import blob_id
E=ROOT/'docs/evidence'
COMMANDS=('gpu','nvidia_smi','lscpu','nvcc','gcc','cmake_version','sanitizer_version','configure','build','ctest','python','verify','memcheck','racecheck','initcheck','synccheck','memcheck_trained','benchmark','benchmark_audit','nvidia_smi_after')

def verify(allow_missing_course=False):
    pin=json.loads((E/'F07_T01_validation.json').read_text(encoding='utf-8')); archive=E/'F07_T01_ColabEvidence.zip'
    require(file_sha(archive)==pin['evidence_zip_sha256'],'archive SHA256')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'archive CRC/duplicate')
        raw={n:z.read(n) for n in z.namelist()}
    require({n:sha(v) for n,v in raw.items()}==pin['evidence_members_sha256'],'archive members')
    m=json.loads(raw['COLAB_BUNDLE_MANIFEST.json']);s=json.loads(raw['run_status.json'])
    require(m['task']==s['task']==pin['task']=='F07-T01' and m['git_head']==pin['base_commit'] and m['git_head'].startswith('819794c') and m['branch']=='feature/cuda-tiled-linear','base identity')
    require(sha(raw['COLAB_BUNDLE_MANIFEST.json'])==s['bundle_manifest_sha256'] and m['files']==pin['bundle_members_sha256'] and len(m['files'])==182,'bundle manifest')
    course=json.loads((ROOT/'reference/upstream_manifest.json').read_text(encoding='utf-8'))['files'];exact=norm=0;missing=[]
    for n,h in m['files'].items():
        p=ROOT/n;require(ROOT in p.resolve().parents,'bundle path')
        if n.startswith('reference/upstream/'):
            k=n.removeprefix('reference/upstream/');require(k in course,'course path')
            if not p.exists() and allow_missing_course:missing.append(n);continue
            v=p.read_bytes();require(blob_id(v)==course[k] and sha(v)==h,'course '+n);exact+=1;continue
        v=p.read_bytes()
        if sha(v)==h:exact+=1;continue
        require(not n.startswith('artifacts/') and b'\x00' not in v,'binary drift '+n)
        lf=v.replace(b'\r\n',b'\n');require(h in (sha(lf),sha(lf.replace(b'\n',b'\r\n'))),'bundle drift '+n);norm+=1
    print(f'PASS: {exact+norm}/182 bundle members ({exact} raw, {norm} newline-equivalent); {len(missing)} course files missing')
    require(s['status']=='pass' and tuple(c['name'] for c in s['commands'])==COMMANDS and all(c['exit_code']==0 for c in s['commands']),'runner status')
    cmd={c['name']:c['argv'] for c in s['commands']}
    require(raw['gpu.txt'].decode().strip()==pin['gpu'] and pin['gpu'].startswith('Tesla T4, 7.5,'),'GPU')
    require(all(x in cmd['configure'] for x in ('-DUSE_CUDA=ON','-DREQUIRE_COURSE_REFERENCE=ON','-DCMAKE_CUDA_ARCHITECTURES=75','-DCMAKE_BUILD_TYPE=Release')),'CUDA flags')
    require('100% tests passed, 0 tests failed out of 18' in raw['ctest.txt'].decode() and 'inference.cuda_linear_opt' in raw['ctest.txt'].decode(),'CTest')
    require(re.search(r'Ran 70 tests in .*?\n\nOK\s*$',raw['python.txt'].decode()) is not None,'Python')
    for tool in ('memcheck','racecheck','initcheck','synccheck'):
        require(cmd[tool][:5]==['compute-sanitizer','--tool',tool,'--error-exitcode','91'] and cmd[tool][-1].endswith('/test_cuda_linear_opt'),'sanitizer command '+tool)
        text=raw[tool+'.txt'].decode();require('PASS: 19 shapes, bias/no-bias, tiles 8/16/32, warp 128/256, automatic, into, repeat, 6 invalid cases' in text,'synthetic tests '+tool)
        require(('RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors') in text,'sanitizer result '+tool)
    print('PASS: T4 SM75 Release, 20 successful commands, 18 CTest, 70 Python, four synthetic sanitizers')
    rn='F07_T01_cuda_linear_opt_colab.json';qn='F07_T01_linear_benchmark_colab.json';r=json.loads(raw[rn]);q=json.loads(raw[qn]);f=frozen(ARTIFACTS)
    for n,v in ((rn,r),(qn,q)):require(json.loads((E/n).read_text(encoding='utf-8'))==v,'report copy '+n)
    for report,expected,sourcepin in ((r,SOURCES,pin['diagnostic_source_sha256_lf']),(q,BENCH_SOURCES,pin['source_sha256_lf'])):
        require(set(report['source_sha256_lf'])==set(expected) and report['source_sha256_lf']==sourcepin,'source set')
        for n,h in sourcepin.items():require(sha((ROOT/n).read_bytes().replace(b'\r\n',b'\n'))==h,'source '+n)
    require(r['fixture_sha256']==FIXTURE_SHA256 and r['weights_sha256']==f['weights_sha256'] and r['input_manifest_sha256']==f['input_manifest_sha256'] and r['atol']==.001 and r['rtol']==.0001,'frozen fixture')
    require(r['weight_roundtrip_verified_models']==3 and r['invalid_cli_rejected']==5,'CLI and weight checks')
    require({'benchmark':q['executable_sha256'],**r['executable_sha256']}==pin['executable_sha256'],'recorded executable hashes')
    require(q['weights_sha256']==f['weights_sha256']['trained'] and q['timing']==TIMING,'benchmark weights/timing')
    captures=json.loads(raw['F07_T01_raw_activations.json']);require(len(captures)==len(r['cases'])==len(f['cases'])==6,'case count')
    stages=count=0;maxima={k:0. for k in ('pytorch','cpu','naive')}
    for c,x,ref in zip(r['cases'],captures,f['cases']):
        require(c['model']==x['model']==ref['model'] and c['tokens']==x['tokens']==ref['tokens'] and c['repeat_exact'] is True,'diagnostic identity')
        require(set(c['stages'])==set(x['gpu'])==set(x['cpu'])==set(x['naive'])==set(GPU_STAGES),'stage set')
        for stage in GPU_STAGES:
            stages+=1;count+=len(x['gpu'][stage]['values'])
            for k,e in (('pytorch',ref['stages'][stage]),('cpu',x['cpu'][stage]),('naive',x['naive'][stage])):
                metric=compare(x['gpu'][stage],e,.001,.0001);require(metric==c['stages'][stage][k],'diagnostic metric '+stage+' '+k);maxima[k]=max(maxima[k],metric['max_abs'])
    require(stages==r['stages_verified']==96 and count==r['values_verified']==100928 and all(r['max_abs_'+k]==v for k,v in maxima.items()),'diagnostic totals')
    print(f'PASS: 96 stages, 100928 values per reference, 302784 raw comparisons recomputed; maxima {maxima}')
    log=raw['memcheck_trained.txt'].decode().splitlines();require(log[-1]=='========= ERROR SUMMARY: 0 errors','trained memcheck result')
    require(cmd['memcheck_trained'][:5]==['compute-sanitizer','--tool','memcheck','--error-exitcode','91'] and cmd['memcheck_trained'][5].endswith('/data_cuda_linear_opt_probe') and cmd['memcheck_trained'][6].endswith('/trained/weights.bin') and cmd['memcheck_trained'][7:]==list(map(str,captures[1]['tokens'])) and captures[1]['model']=='trained','trained memcheck command')
    actual=json.loads(next(l for l in log if l.startswith('{')));require(actual==captures[1]['gpu'] and sum(len(v['values']) for v in actual.values())==55296,'trained memcheck capture')
    print('PASS: trained memcheck, 55296 values exactly match normal diagnostic')
    binary=raw['F07_T01_linear_outputs.f32'];require(sha(binary)==q['capture_sha256'],'FP32 capture SHA256')
    a=audit(q['raw_rows'],binary);require(a==q['results'],'benchmark recomputation')
    require((a['rows'],a['measured'],a['warmup'],a['values_checked'],a['captured_values'],len(a['summary']))==(900,750,150,42292224,3524352,75),'benchmark counts')
    winners=[min((v for v in a['summary'] if v['operation']==op and v['prompt']==n),key=lambda v:v['latency_ms']['median']) for op,_,_ in OPS for n in LENGTHS]
    require(winners==pin['winners'],'winner table')
    require(raw['benchmark.txt']==raw['benchmark_audit.txt'],'benchmark replay log')
    print('PASS: 900 rows, 750 measured + 150 warmup, 42292224 runner-checked values, 3524352 captured FP32; all metrics, digests and statistics exact')
    print('F07-T01 validation complete' if not missing else 'F07-T01 local audit complete (course bytes pending)')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-course',action='store_true',help='local reconstruction only; never use for merge gate');verify(p.parse_args().allow_missing_course)
