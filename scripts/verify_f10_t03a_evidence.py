"""Strict archived natural-trajectory and same-prefix replay audit. NumPy required, no Torch/GPU needed."""
import argparse,json,re,zipfile
from pathlib import Path
import benchmark_sampled as v
from package_sampled_colab import member_names
from benchmark_unified import ARTIFACTS,controls
from verify_generation import MERGES,MERGES_SHA
from replay_sampled_colab import audit_natural,audit_replay
ROOT=v.ROOT; BASE=ROOT/'docs/evidence'; P='F10_T03A_'; need=v.require

def matches(raw,h,text):
    if v.sha(raw)==h:return True
    if not text or b'\0' in raw:return False
    lf=raw.replace(b'\r\n',b'\n');return h in (v.sha(lf),v.sha(lf.replace(b'\n',b'\r\n')))

def counts(s,expected):
    need(tuple(s[k] for k in ('measured','warmup','captured_logits','decisions'))==expected,'counts')

def checked_zip(path):
    z=zipfile.ZipFile(path);need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'archive integrity '+path.name);return z

def j(z,n):return json.loads(z.read(n))

def regressions(z):
    need('100% tests passed, 0 tests failed out of 24' in z.read('ctest.txt').decode() and re.search(r'Ran 131 tests.*\n\nOK',z.read('python.txt').decode()),'regressions')
    need('Tesla T4, 7.5' in z.read('gpu.txt').decode() and 'V13.0.88' in z.read('nvcc.txt').decode(),'GPU environment')
    cache=z.read('CMakeCache.txt').decode();need(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75')),'build configuration')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();pin=v.read(BASE/(P+'validation.json'));need(pin['task']=='F10-T03A','validation identity');v.prior(a.allow_missing_local)
    for n,h in pin['evidence_sha256'].items():need(matches((BASE/n).read_bytes(),h,n.endswith(('.txt','.json'))),'evidence hash '+n)
    with checked_zip(BASE/(P+'ColabEvidence_failed.zip')) as initial, checked_zip(BASE/(P+'DiagnosticEvidence.zip')) as d, checked_zip(BASE/(P+'ReplayEvidence.zip')) as replay:
        m=j(initial,'COLAB_BUNDLE_MANIFEST.json');s=j(initial,'run_status.json');ds=j(d,'run_status.json');rs=j(replay,'run_status.json');r=j(d,'raw_report.json')
        need(m['schema_version']==1 and m['task']=='F10-T03A' and m['branch']=='feature/sampled-scoreboard' and m['git_head'].startswith('6b0039c') and d.read('COLAB_BUNDLE_MANIFEST.json')==initial.read('COLAB_BUNDLE_MANIFEST.json'),'bundle identity')
        need(m['files']==pin['bundle_members_sha256'] and set(m['files'])==member_names() and len(m['files'])==306,'bundle closure');exact=equiv=0;missing=[]
        for n,h in m['files'].items():
            f=ROOT/n;need(ROOT in f.resolve().parents and not f.is_symlink(),'unsafe '+n)
            if not f.is_file():
                need(a.allow_missing_local and (n.startswith('reference/upstream/') or n=='models/bpe/cpu_seq/merges.tsv'),'missing '+n);missing.append(n);continue
            b=f.read_bytes()
            if v.sha(b)==h:exact+=1;continue
            need(matches(b,h,not n.startswith(('artifacts/','reference/upstream/','models/'))),'bundle drift '+n);equiv+=1
        need(m['files'][MERGES.relative_to(ROOT).as_posix()]==MERGES_SHA,'BPE pin');need(all(m['files'].get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in controls('formal')['artifact_sha256'].items()),'frozen model pins')
        print(f'PASS: {exact+equiv}/306 bundle members ({exact} raw, {equiv} newline-equivalent); {len(missing)} unavailable',flush=True)
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','formal'];need(s['task']=='F10-T03A' and s['status']=='failed' and s['bundle_manifest_sha256']==v.sha(initial.read('COLAB_BUNDLE_MANIFEST.json')) and [c['name'] for c in s['commands']]==names and [c['exit_code'] for c in s['commands']]==[0]*9+[1] and 'ValueError: capture tolerance' in initial.read('formal.txt').decode(),'initial failure identity')
        need(ds['task']=='F10-T03A' and ds['kind']=='diagnostic-rerun' and ds['status']=='failed' and ds['failure']=='capture tolerance' and ds['reused_build'] and ds['executable_sha256']==r['executable_sha256'] and [c['name'] for c in ds['commands']]==['gpu','nvcc','gcc','cmake_version','lscpu','ctest','python'] and all(c['exit_code']==0 for c in ds['commands']),'diagnostic identity')
        for n in ('build.txt','ctest.txt','failure.txt','formal.txt','python.txt','run_status.json'):need(d.read('original_'+n)==initial.read(n),'original trace '+n)
        for n in ('CMakeCache.txt','compile_commands.json','cuda_batch_scaled.cu'):need(d.read(n)==initial.read(n),'reused build '+n)
        for z in (initial,d):regressions(z)
        original=(ROOT/'src/inference/cuda_batch.cu').read_text(encoding='utf-8');need(original.count('if(bytes_>default_max_weight_bytes)')==1 and original.count('make_cuda_batch(')==1,'original guard/factory');derived=original.replace('if(bytes_>default_max_weight_bytes)','if(bytes_>4ULL*1024*1024*1024)').replace('make_cuda_batch(','make_cuda_batch_scaled(');need(d.read('cuda_batch_scaled.cu').decode()==derived,'scaled CUDA derivation');need(any('cuda_batch_scaled.cu' in c['file'] and 'compute_75' in c['command'] for c in j(d,'compile_commands.json')),'scaled compile command')
        for z,name,h in ((d,'diagnose_sampled_colab.py',ds['script_sha256']),(replay,'replay_sampled_colab.py',rs['script_sha256'])):need(v.sha(z.read(name))==h and matches((ROOT/'scripts'/name).read_bytes(),h,True),'helper identity '+name)
        need(rs['task']=='F10-T03A' and rs['kind']=='same-prefix-replay' and rs['status']=='pass' and rs['diagnostic_sha256']==v.file_sha(BASE/(P+'DiagnosticEvidence.zip')) and 'Tesla T4, 7.5' in replay.read('gpu.txt').decode(),'replay identity')
        print('PASS: original failure preserved, diagnostic reused T4 SM75 Release build, 24 CTest and 131 Python, exact scaled CUDA derivation',flush=True)
        natural,target=audit_natural(v,r,d.read('raw_capture.fp32'));need(natural==j(replay,'natural_audit.json')==pin['natural_summary'],'natural summary')
        need(all(x['torch_environment']['device_name']=='Tesla T4' for c in r['cases'] for x in c['backends'] if x['label']=='Torch-GPU'),'Torch device')
        print('PASS: 220 measured +44 warmup, 3070 natural decisions, 3132416 equal-history logits; 11264 deferred',flush=True)
        env=j(replay,'torch_environment.json');old_env=target[-1];need(env['device_name']=='Tesla T4' and all(env[k]==old_env[k] for k in ('device','version','threads','precision','tf32','cudnn_tf32','math_sdp','flash_sdp','mem_efficient_sdp')),'replay environment')
        replay_summary=audit_replay(v,target,replay.read('replay_capture.fp32'),j(replay,'replay_rows.json'));need(replay_summary==j(replay,'replay_audit.json')==pin['replay_summary'] and replay_summary['compared_logits']==212992 and replay_summary['decisions']==192,'replay summary')
        print('PASS: 212992 forced-prefix replay logits, 192 independently sampled IDs, all argmax; all deferred logits covered',flush=True)
    checks=v.read(BASE/(P+'local_checks.json'));need(checks['source_sha256_lf']==v.source_pins() and checks['ctest_passed']==14 and checks['python_passed']==131 and checks['host_cuda_adapter_syntax_exit']==0,'local checks')
    for suffix,key,expected in [('linux','smoke',(18,9,450560,440)),('linux_no_torch','smoke_no_torch',(10,5,228352,223))]:
        stem=P+'sampled_'+suffix;r=v.read(BASE/(stem+'.json'));ls=v.audit(r,(BASE/(stem+'.fp32')).read_bytes());counts(ls,expected);need(ls==checks[key],'local summary '+key)
    print('PASS: Linux both smoke captures, 14 CTest, 131 Python',flush=True)
    terminal=(BASE/(P+'windows_terminal.txt')).read_text(encoding='utf-8');need('100% tests passed, 0 tests failed out of 15' in terminal and re.search(r'Ran 131 tests.*\n\nOK',terminal) and terminal.count('PASS: 10 measured + 5 warmup; 228352 captured logits; 223 independently checked sampling decisions; max abs=0')==2 and 'PASS: 306 files, complete frozen dependency closure' in terminal,'Windows terminal')
    win=BASE/(P+'sampled_windows.json');cap=BASE/(P+'sampled_windows.fp32')
    if win.is_file() and cap.is_file():
        w=v.read(win);need(w['mode']=='smoke' and w['environment']['platform'].startswith('Windows') and not w['missing'] and not w['torch_cpu'],'Windows identity');ws=v.audit(w,cap.read_bytes(),a.build_dir);counts(ws,(10,5,228352,223));need(ws['max_abs']==0,'Windows error')
        for g in ws['groups']:
            line=f"PASS: {g['case']} {g['backend']} {g['latency_ms']['median']:.4f} ms; {g['tokens_s']['median']:.2f} tokens/s";need(terminal.count(line)==2,'Windows terminal metrics '+line)
        print('PASS: Windows original FP32 capture, sampled trajectories, raw statistics, terminal and executable hash')
    else:
        need(a.allow_missing_local,'original Windows JSON and FP32 capture required');print('PARTIAL: Windows originals and executable not supplied locally')
    print('F10-T03A validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))
if __name__=='__main__':main()
