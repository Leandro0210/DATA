"""Audit F10-T02 archived captures, generated weights, statistics and original Windows binary."""
import argparse,json,re,zipfile
from pathlib import Path
import benchmark_scaling as v
from package_scaling_colab import member_names
from benchmark_unified import ARTIFACTS,controls
from verify_generation import MERGES,MERGES_SHA
ROOT=v.ROOT; BASE=ROOT/'docs/evidence'; P='F10_T02_'; need=v.require

def matches(raw,h,text):
    if v.sha(raw)==h:return True
    if not text or b'\0' in raw:return False
    lf=raw.replace(b'\r\n',b'\n');return h in (v.sha(lf),v.sha(lf.replace(b'\n',b'\r\n')))

def counts(s,expected):
    need(tuple(s[k] for k in ('measured','warmup','captured_logits','compared_logits'))==expected,'counts')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=v.read(BASE/(P+'validation.json'));need(pin['task']=='F10-T02','validation identity');v.prior(a.allow_missing_local)
    for n,h in pin['evidence_sha256'].items():need(matches((BASE/n).read_bytes(),h,n.endswith(('.txt','.json'))),'evidence hash '+n)
    with zipfile.ZipFile(BASE/(P+'ColabEvidence.zip')) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==18,'archive integrity')
        m=json.loads(z.read('COLAB_BUNDLE_MANIFEST.json'));s=json.loads(z.read('run_status.json'));need(m['schema_version']==1 and m['task']=='F10-T02' and m['branch']=='feature/scaling-benchmark' and m['git_head'].startswith('8747bc6'),'bundle identity')
        need(m['files']==pin['bundle_members_sha256'] and set(m['files'])==member_names() and len(m['files'])==298,'bundle closure');exact=equiv=0;missing=[]
        for n,h in m['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe '+n)
            if not f.is_file():
                need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:exact+=1;continue
            need(matches(b,h,not n.startswith(('artifacts/','reference/upstream/','models/'))),'bundle drift '+n);equiv+=1
        need(m['files'][MERGES.relative_to(ROOT).as_posix()]==MERGES_SHA,'BPE pin');need(all(m['files'].get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in controls('formal')['artifact_sha256'].items()),'frozen model pins')
        print(f'PASS: {exact+equiv}/298 bundle members ({exact} raw, {equiv} newline-equivalent); {len(missing)} unavailable',flush=True)
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','formal','audit'];need(s['task']=='F10-T02' and s['status']=='pass' and s['bundle_manifest_sha256']==v.sha(z.read('COLAB_BUNDLE_MANIFEST.json')) and [c['name'] for c in s['commands']]==names and all(c['exit_code']==0 for c in s['commands']),'command status')
        need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment');cache=z.read('CMakeCache.txt').decode();need(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build configuration')
        need('100% tests passed, 0 tests failed out of 24' in z.read('ctest.txt').decode() and re.search(r'Ran 126 tests.*\n\nOK',z.read('python.txt').decode()),'regressions')
        original=(ROOT/'src/inference/cuda_batch.cu').read_text(encoding='utf-8');need(original.count('if(bytes_>default_max_weight_bytes)')==1 and original.count('make_cuda_batch(')==1,'original guard/factory');derived=original.replace('if(bytes_>default_max_weight_bytes)','if(bytes_>4ULL*1024*1024*1024)').replace('make_cuda_batch(','make_cuda_batch_scaled(');need(z.read('cuda_batch_scaled.cu').decode()==derived,'scaled CUDA derivation');need(any('cuda_batch_scaled.cu' in c['file'] and 'compute_75' in c['command'] for c in json.loads(z.read('compile_commands.json'))),'scaled compile command')
        print('PASS: T4 SM75 Release, 11 commands, 24 CTest, 126 Python, exact scaled CUDA derivation',flush=True)
        r=json.loads(z.read(P+'scaling_colab.json'));need(r['mode']=='formal' and not r['missing'] and len(r['cases'])==13,'formal identity');cs=v.audit(r,z.read(P+'scaling_colab.fp32'));counts(cs,(340,68,1314816,1314816));need(cs==pin['colab_summary'] and len(cs['groups'])==34,'formal summary')
        need(all(x['torch_environment']['device_name']=='Tesla T4' for c in r['cases'] for x in c['backends'] if x['label']=='Torch-GPU'),'Torch device')
        print('PASS: 13 cases, 34 groups, 408 rounds, 1314816 captured/comparison logits, regenerated weight hashes, all argmax and raw summaries',flush=True)
    checks=v.read(BASE/(P+'local_checks.json'));need(checks['source_sha256_lf']==v.source_pins() and checks['derived_cuda_sha256']==v.sha(derived.encode()) and checks['ctest_passed']==14 and checks['python_passed']==126 and all(checks[k]==0 for k in ('build_exit_code','ctest_exit_code','python_exit_code','smoke_exit_code','smoke_no_torch_exit_code')),'local checks')
    for suffix,key,expected in [('linux','smoke',(32,16,108544,108544)),('linux_no_torch','smoke_no_torch',(20,10,61440,61440))]:
        stem=P+'scaling_'+suffix;r=v.read(BASE/(stem+'.json'));ls=v.audit(r,(BASE/(stem+'.fp32')).read_bytes());counts(ls,expected);need(ls==checks[key],'local summary '+key)
    print('PASS: Linux both smoke captures, 14 CTest, 126 Python',flush=True)
    terminal=(BASE/(P+'windows_terminal.txt')).read_text(encoding='utf-8');need('100% tests passed, 0 tests failed out of 15' in terminal and re.search(r'Ran 126 tests.*\n\nOK',terminal) and terminal.count('PASS: 20 measured + 10 warmup, 61440 captured/comparison logits; max abs=0')==2 and 'PASS: 298 files, complete frozen dependency closure' in terminal,'Windows terminal')
    win=BASE/(P+'scaling_windows.json');cap=BASE/(P+'scaling_windows.fp32')
    if win.is_file() and cap.is_file():
        w=v.read(win);need(w['mode']=='smoke' and w['environment']['platform'].startswith('Windows') and not w['missing'] and not w['cpu_torch'],'Windows identity');ws=v.audit(w,cap.read_bytes(),a.build_dir);counts(ws,(20,10,61440,61440));need(ws['max_abs']==0,'Windows error')
        for g in ws['groups']:
            line=f"PASS: {g['case']} {g['backend']} {g['latency_ms']['median']:.4f} ms; {g['tokens_s']['median']:.2f} tokens/s";need(terminal.count(line)==2,'Windows terminal metrics '+line)
        print('PASS: Windows original FP32 capture, weight hashes, raw statistics, terminal and executable hash')
    else:
        need(a.allow_missing_local,'original Windows JSON and FP32 capture required');print('PARTIAL: Windows originals and executable not supplied locally')
    print('F10-T02 validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))
if __name__=='__main__':main()
