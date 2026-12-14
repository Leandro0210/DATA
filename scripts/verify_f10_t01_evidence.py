"""Audit archived F10-T01 evidence; strict mode verifies the original Windows capture and binary."""
import argparse,json,re,zipfile
from pathlib import Path
import benchmark_unified as v
from package_unified_colab import member_names
from verify_generation import MERGES, MERGES_SHA
ROOT=v.ROOT
BASE=ROOT/'docs/evidence'
need=v.require
read=v.read
PREFIX='F10_T01_'

def matches(raw,h,text):
    if v.sha(raw)==h:return True
    if not text or b'\0' in raw:return False
    lf=raw.replace(b'\r\n',b'\n')
    return h in (v.sha(lf),v.sha(lf.replace(b'\n',b'\r\n')))

def check_counts(s,expected):
    need(tuple(s[k] for k in ('measured_runs','warmup_runs','captured_logits','runner_checked_logits'))==expected,'report counts')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=read(BASE/(PREFIX+'validation.json'));v.prior(a.allow_missing_local)
    need(pin['task']=='F10-T01','validation identity')
    for n,h in pin['evidence_sha256'].items():need(matches((BASE/n).read_bytes(),h,n.endswith(('.txt','.json'))),'evidence hash '+n)
    with zipfile.ZipFile(BASE/(PREFIX+'ColabEvidence.zip')) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==17,'archive integrity')
        m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'))
        need(m['schema_version']==1 and m['task']=='F10-T01' and m['branch']=='feature/unified-inference-benchmark' and m['git_head'].startswith('44985e8'),'bundle identity')
        need(m['files']==pin['bundle_members_sha256'] and set(m['files'])==member_names() and len(m['files'])==290,'bundle closure')
        exact=equiv=0;missing=[]
        for n,h in m['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe '+n)
            if not f.is_file():
                need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:exact+=1;continue
            need(matches(b,h,not n.startswith(('artifacts/','reference/upstream/','models/'))),'bundle drift '+n);equiv+=1
        need(m['files'][MERGES.relative_to(ROOT).as_posix()]==MERGES_SHA,'BPE pin')
        need(all(m['files'].get((v.ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in v.controls('formal')['artifact_sha256'].items()),'frozen artifacts')
        print(f'PASS: {exact+equiv}/290 bundle members ({exact} raw, {equiv} newline-equivalent); {len(missing)} unavailable')
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','formal','audit']
        need(s['task']=='F10-T01' and s['status']=='pass' and s['bundle_manifest_sha256']==v.sha(z.read('COLAB_BUNDLE_MANIFEST.json')) and [c['name'] for c in s['commands']]==names and all(c['exit_code']==0 for c in s['commands']),'command status')
        need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment')
        cache=z.read('CMakeCache.txt').decode();need(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build config')
        need('100% tests passed, 0 tests failed out of 24' in z.read('ctest.txt').decode() and re.search(r'Ran 121 tests.*\n\nOK',z.read('python.txt').decode()),'regression')
        print('PASS: T4 SM75 Release, 11 commands, 24 CTest, 121 Python')
        r=json.loads(z.read(PREFIX+'unified_colab.json'));cs=v.audit(r,z.read(PREFIX+'unified_colab.fp32'));check_counts(cs,(300,60,491520,5898240));need(cs==pin['colab_summary'] and cs['labels']==list(v.CPP)+list(v.TORCH[:2]),'formal summary')
        t=r['torch']['Torch-compiled'];need(t['status']=='unavailable' and 'A compilation subprocess exited unexpectedly' in t['log'] and t['reason']==pin['compiled_reason'],'compiled diagnosis');need(r['torch']['Torch-GPU']['environment']['device_name']=='Tesla T4','Torch GPU device')
        print('PASS: 360 rounds, 491520 captured logits, 5898240 runner-checked logits, 6 backends, all raw summaries; compiled unavailable (archived)')
    local=read(BASE/(PREFIX+'unified_linux.json'));ls=v.audit(local,(BASE/(PREFIX+'unified_linux.fp32')).read_bytes());check_counts(ls,(12,6,30720,92160));need(ls==pin['linux_summary'],'Linux summary')
    frozen=read(BASE/(PREFIX+'torch_frozen_linux.json'));need(frozen['source_sha256_lf']==v.source_pins(),'frozen source pins')
    fs={n:v.frozen_audit(x['vectors'],dict(model=n,config=read(v.ARTIFACTS/n/'config.json'))) for n,x in frozen['models'].items()}
    checks=read(BASE/(PREFIX+'local_checks.json'));need(fs==checks['frozen']==pin['linux_frozen'] and sum(x['logits'] for x in fs.values())==50176,'frozen checks');need(checks['ctest']['passed']==14 and checks['python']['passed']==121 and all(checks[k]['exit_code']==0 for k in ('build','ctest','python')) and checks['smoke']['summary']==ls,'Linux regressions')
    print('PASS: Linux smoke, 50176 frozen logits, 14 CTest, 121 Python')
    initial=(BASE/(PREFIX+'windows_terminal.txt')).read_text(encoding='utf-8');follow=(BASE/(PREFIX+'windows_followup.txt')).read_text(encoding='utf-8')
    need('100% tests passed, 0 tests failed out of 15' in initial and re.search(r'Ran 121 tests.*\n\nOK',initial),'Windows regression')
    need(follow.count('PASS: 8 measured + 4 warmup, 20480 captured logits, 61440 runner-checked logits; 2 backends')==2 and 'PASS: 290 files, complete frozen dependency closure' in follow,'Windows followup')
    win=BASE/(PREFIX+'unified_windows.json');cap=BASE/(PREFIX+'unified_windows.fp32')
    if win.is_file() and cap.is_file():
        w=read(win);need(w['mode']=='smoke' and w['environment']['platform'].startswith('Windows') and not w['missing'] and not w['torch_requested'],'Windows identity');ws=v.audit(w,cap.read_bytes(),a.build_dir);check_counts(ws,(8,4,20480,61440))
        for g in ws['groups']:
            line=f"PASS: N={g['prompt']} {g['backend']}: prefill {g['prefill_ms']['median']:.4f} ms, decode {g['decode_ms_per_token']['median']:.4f} ms/token";need(follow.count(line)==2,'Windows terminal metrics')
        print('PASS: Windows original FP32 capture, raw statistics, terminal and executable hash')
    else:
        need(a.allow_missing_local,'original Windows JSON and FP32 capture required');print('PARTIAL: Windows originals and executable not supplied locally')
    print('F10-T01 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))
if __name__=='__main__':main()
