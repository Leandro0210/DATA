"""Recompute F08-T03 evidence without rerunning inference. Strict mode needs Windows archive and all original inputs."""
import argparse
import json
import platform
import re
import zipfile
from pathlib import Path
from benchmark_kv_cache import ROOT, ARTIFACTS, audit, sha, file_sha, require, exe_path
from verify_f08_t02_evidence import check_members
from package_kv_cache_colab import prior

BASE = ROOT / 'docs/evidence'
PIN = BASE / 'F08_T03_validation.json'
MODES = ('smoke', 'greedy', 'formal')
COMMANDS = ('gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','smoke','smoke_audit','greedy','greedy_audit','formal','formal_audit')

def load(raw):
    return json.loads(raw)

def audit_archive(path, modes, cuda, colab=False, build=None):
    reports = {}
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), 'archive CRC or duplicate')
        for mode in modes:
            name = f'F08_T03_{mode}_colab' if colab else mode
            r = load(z.read(name+'.json')); cap = z.read(name+'.bin')
            require(r['mode']==mode and len(r['backends'])==(8 if cuda else 4), 'mode/backend mismatch')
            require(re.fullmatch('[0-9a-f]{64}',r['executable_sha256']) is not None, 'executable digest')
            audit(r,cap,ARTIFACTS,build)
            reports[mode] = r
            print(f'PASS: {path.name} {mode}: {r["measured_runs"]} measured + {r["warmup_runs"]} warmup; {r["logits_verified"]} runner-checked logits; {len(cap)//4} captured FP32; max abs={r["max_abs_sequential"]:.9g}')
    require(len({r['executable_sha256'] for r in reports.values()})==1, 'executable changed across modes')
    return reports

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-missing-local',action='store_true',help='partial audit only; never sufficient for merge')
    p.add_argument('--windows-build',type=Path,default=ROOT/'build')
    a=p.parse_args(); pin=load(PIN.read_bytes())
    path=BASE/'F08_T03_ColabEvidence.zip'
    for n,h in pin['evidence_sha256'].items():
        raw=(BASE/n).read_bytes()
        require(sha(raw)==h or (n.endswith('.txt') and sha(raw.replace(b'\r\n',b'\n'))==h),'evidence hash '+n)
    with zipfile.ZipFile(path) as z:
        raw=z.read('COLAB_BUNDLE_MANIFEST.json');m=load(raw);s=load(z.read('run_status.json'))
        require(m['task']=='F08-T03' and m['git_head'].startswith('177632a') and m['branch']=='feature/kv-cache-benchmark','manifest identity')
        require(m['files']==pin['bundle_members_sha256'] and len(m['files'])==242,'bundle pins')
        require(sha(raw)==s['bundle_manifest_sha256']==pin['manifest_sha256'],'manifest digest')
        check_members(m['files'],a.allow_missing_local); prior(a.allow_missing_local)
        require(s['task']=='F08-T03' and s['status']=='pass' and tuple(x['name'] for x in s['commands'])==COMMANDS and all(x['exit_code']==0 for x in s['commands']),'runner status')
        require('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU/compiler')
        c=z.read('CMakeCache.txt').decode();require(all(x in c for x in ('CMAKE_BUILD_TYPE:STRING=Release','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75','USE_CUDA:BOOL=ON','REQUIRE_COURSE_REFERENCE:BOOL=ON')),'CMake config')
        require('100% tests passed, 0 tests failed out of 22' in z.read('ctest.txt').decode() and re.search(r'Ran 103 tests.*\n\nOK',z.read('python.txt').decode()),'test logs')
        commands=load(z.read('compile_commands.json'))
        require(any('kv_cache_benchmark.cpp' in x['file'] and '-DDATA_CACHE_BENCH_CUDA=1' in x['command'] and '-O3' in x['command'] for x in commands),'benchmark build flags')
    print('PASS: T4 SM75 Release, 15 successful commands, 22 CTest, 103 Python')
    colab=audit_archive(path,MODES,True,True)
    for mode,r in colab.items():
        require(r['summary']==pin['colab_summary'][mode],'pinned summary')
        require(r['environment']['platform'].startswith('Linux'),'Colab environment')
    linux=audit_archive(BASE/'F08_T03_linux_evidence.zip',MODES[:2],False)
    require(all(r['max_abs_sequential']==0 for r in linux.values()),'Linux CPU error')
    win=BASE/'F08_T03_WindowsEvidence.zip'
    if not win.is_file():
        require(a.allow_missing_local,'copy Windows archive into docs/evidence before strict audit')
        print('PARTIAL: Windows archive not received; terminal only')
    else:
        build=a.windows_build.resolve() if platform.system()=='Windows' else None
        w=audit_archive(win,MODES[:2],False,build=build)
        for mode,r in w.items():
            require(r['environment']['platform'].startswith('Windows') and r['max_abs_sequential']==0,'Windows platform/error')
            require(r['measured_runs']==({'smoke':16,'greedy':4}[mode]) and r['warmup_runs']==({'smoke':8,'greedy':4}[mode]),'Windows counts')
            # Compare the rounded medians in the recorded terminal to the original Windows report.
            for g,expected in zip(r['summary'],pin['windows_terminal_medians'][mode]):
                require([g['prompt'],g['backend']]==expected[:2],'Windows row order')
                require(all(abs(g[k]['median']-v)<=0.000051 for k,v in zip(('prefill_ms','decode_ms_per_token','total_ms'),expected[2:])), 'Windows terminal median mismatch')
        print('PASS: Windows archived raw traces, terminal medians and 50 frozen greedy IDs per variant; executable hash '+('verified' if build else 'recorded'))
    print('F08-T03 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))

if __name__=='__main__':main()
