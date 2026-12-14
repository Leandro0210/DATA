"""Audit archived host concurrency evidence; strict mode requires the Windows report and executable."""
import argparse
import json
import re
from pathlib import Path
from verify_request_server import ROOT, SOURCES, EXPECTED, sha, require, prior

BASE = ROOT / 'docs/evidence'
PIN = BASE / 'F09_T01_validation.json'

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def lf_sha(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))

def audit_report(report, platform, pins, missing):
    require(report['schema_version']==1 and report['task']=='F09-T01' and report['status']=='pass' and report['engine']=='simulated', 'report identity')
    require(report['platform'].startswith(platform), 'platform mismatch')
    require(report['runs']==100 and report['clients']==[1,4,16] and report['requests_per_client']==12, 'stress schedule')
    require(report['client_completions']==sum(report['clients'])*report['requests_per_client']*report['runs']==25200, 'stress counts')
    require(report['stdout']==list(EXPECTED), 'stress output')
    require(report['source_sha256_lf']==pins, 'source pins')
    require(report['prior_members']==242-len(missing) and sorted(report['missing'])==sorted(missing), 'prior member count')
    require(re.fullmatch(r'[0-9a-f]{64}',report['executable_sha256']) is not None, 'executable digest')
    print(f'PASS: {platform}: 100 iterations, 25200 client completions, expected output and source pins')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-missing-local',action='store_true',help='partial audit only; not sufficient for merge')
    p.add_argument('--build-dir',type=Path,default=ROOT/'build')
    a=p.parse_args(); pin=read_json(PIN)
    prior(a.allow_missing_local)
    pins={n:lf_sha(ROOT/n) for n in SOURCES}
    require(pins==pin['source_sha256_lf'],'current source hashes')
    for n,h in pin['evidence_sha256_lf'].items():
        require(lf_sha(BASE/n)==h,'evidence hash '+n)
    linux=read_json(BASE/'F09_T01_stress_linux.json')
    audit_report(linux,'Linux',pins,pin['linux_missing'])
    checks=read_json(BASE/'F09_T01_local_checks.json')
    require(checks['ctest']['passed']==13 and checks['python_tests']['passed']==103 and checks['stress']=={'runs':100,'client_completions':25200}, 'Linux tests')
    for sanitizer in ('tsan','ubsan'):
        require(checks[sanitizer]['exit_code']==0 and checks['logs'][sanitizer].splitlines()==list(EXPECTED),sanitizer+' evidence')
    require('100% tests passed, 0 tests failed out of 13' in checks['logs']['ctest'] and re.search(r'Ran 103 tests.*\n\nOK',checks['logs']['python']), 'Linux regression logs')
    print('PASS: Linux regression and TSAN/UBSan archived logs')
    terminal=(BASE/'F09_T01_windows_terminal.txt').read_text(encoding='utf-8')
    for line in (*EXPECTED,'100% tests passed, 0 tests failed out of 14','Ran 103 tests in 5.851s','PASS: 242/242 prior members; 0 missing; CMake prefix preserved','PASS: 100/100 stress iterations, 25200 client completions; 1/4/16 clients; FIFO, bounded queue, exceptions, owner and graceful shutdown'):
        require(line in terminal,'Windows terminal missing '+line)
    require(re.search(r'Ran 103 tests.*\n\nOK',terminal),'Windows Python result')
    print('PASS: Windows terminal, 14 CTest, 103 Python, stress completion counts')
    win=BASE/'F09_T01_stress_windows.json'
    if win.is_file():
        report=read_json(win);audit_report(report,'Windows',pins,[])
        exe=a.build_dir/'test_request_server.exe'
        require(exe.is_file() and sha(exe.read_bytes())==report['executable_sha256'],'Windows executable hash')
        print('PASS: Windows executable hash verified')
    else:
        require(a.allow_missing_local,'Windows report required; use original report in docs/evidence')
        print('PARTIAL: Windows JSON/executable not received; terminal only')
    print('F09-T01 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))

if __name__=='__main__':main()
