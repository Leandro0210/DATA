"""Audit S4/S6/S7 archived evidence. Strict mode requires original train split,
reference files and Windows smoke directory/executable. NumPy, not Torch, required.
"""
import argparse,json,re,tempfile,zipfile
from pathlib import Path
from unittest.mock import patch
import benchmark_complementary as v
from package_complementary_colab import EXTRA_PINS
from benchmark_unified import ARTIFACTS,controls
ROOT=v.ROOT; BASE=ROOT/'docs/evidence'; P='F10_T03B_'; need=v.require

def checked_extract(z,d):
    names=z.namelist();need(len(names)==len(set(names)) and z.testzip() is None,'archive integrity')
    for n in names:
        p=d/n;need(d.resolve() in p.resolve().parents and not n.endswith('/'),'archive path '+n)
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))

def check(a):
    v.prior(a.allow_missing_local); pin=v.read(BASE/(P+'validation.json')) if not a.make_pin else None
    paths=[P+'ColabEvidence.zip',P+'local_smoke.zip',P+'local_checks.json',P+'windows_terminal.txt']
    evidence={n:v.file_sha(BASE/n) for n in paths}
    if pin:
        for n,h in pin['evidence_sha256'].items():need(v.matches((BASE/n).read_bytes(),h,n.endswith(('.json','.txt'))),'evidence hash '+n)
    with tempfile.TemporaryDirectory(prefix='f103b_audit_') as t:
        tmp=Path(t); d=tmp/'colab';d.mkdir()
        with zipfile.ZipFile(BASE/(P+'ColabEvidence.zip')) as z:checked_extract(z,d)
        m=v.read(d/'COLAB_BUNDLE_MANIFEST.json');s=v.read(d/'run_status.json');files=m['files'];need(m['task']=='F10-T03B' and m['schema_version']==1 and m['branch']==v.BRANCH and m['git_head'].startswith(v.HEAD),'bundle identity');need(len(files)==321 and set(files)==v.member_names(),'bundle closure')
        if pin:need(files==pin['bundle_members_sha256'],'bundle pin')
        exact=equiv=0;missing=[]
        allowed={v.MERGES.relative_to(ROOT).as_posix()}|{(v.DATA/n).relative_to(ROOT).as_posix() for n in ('manifest.json','train.txt','train.offsets.tsv')}
        for n,h in files.items():
            p=ROOT/n;need(ROOT in p.resolve().parents and not p.is_symlink(),'unsafe '+n)
            if not p.is_file():need(a.allow_missing_local and (n in allowed or n.startswith('reference/upstream/')),'missing '+n);missing.append(n);continue
            raw=p.read_bytes()
            if v.sha(raw)==h:exact+=1;continue
            need(v.matches(raw,h,not n.startswith(('artifacts/','reference/upstream/','models/','data/'))),'bundle drift '+n);equiv+=1
        for n,h in EXTRA_PINS.items():need(v.matches((ROOT/n).read_bytes(),h,n.endswith('.json')),'extra pin '+n)
        frozen=v.read(v.CORPUS_PIN);need(all(files[(v.DATA/n).relative_to(ROOT).as_posix()]==frozen['files'][n] for n in ('train.txt','train.offsets.tsv')),'train pins');need(files[v.MERGES.relative_to(ROOT).as_posix()]==v.MERGES_SHA,'merges pin');need(all(files.get((ARTIFACTS/n).relative_to(ROOT).as_posix())==h for n,h in controls('formal')['artifact_sha256'].items()),'model pins')
        if not a.allow_missing_local:v.verify_train(v.DATA,v.CORPUS_PIN);v.verify_refs(verify_only=True)
        print(f'PASS: {exact+equiv}/321 bundle members ({exact} raw, {equiv} newline-equivalent); {len(missing)} unavailable')
        names=['gpu','nvcc','gcc','cmake_version','lscpu','configure','build','ctest','python','runtime_versions','formal','audit'];need(s['task']=='F10-T03B' and s['status']=='pass' and s['bundle_manifest_sha256']==v.file_sha(d/'COLAB_BUNDLE_MANIFEST.json') and [x['name'] for x in s['commands']]==names and all(x['exit_code']==0 for x in s['commands']),'run status')
        need('Tesla T4, 7.5' in (d/'gpu.txt').read_text(encoding='utf-8') and 'V13.0.88' in (d/'nvcc.txt').read_text(encoding='utf-8'),'GPU');need('100% tests passed, 0 tests failed out of 24' in (d/'ctest.txt').read_text(encoding='utf-8') and re.search(r'Ran 136 tests.*\n\nOK',(d/'python.txt').read_text(encoding='utf-8')),'regression')
        cache=(d/'CMakeCache.txt').read_text(encoding='utf-8');need(all(x in cache for x in ('CMAKE_BUILD_TYPE:STRING=Release','USE_CUDA:BOOL=ON','CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=75','REQUIRE_COURSE_REFERENCE:BOOL=ON')),'configuration')
        original=(ROOT/'src/inference/cuda_batch.cu').read_text(encoding='utf-8');need((d/'cuda_batch_scaled.cu').read_text(encoding='utf-8')==original.replace('if(bytes_>default_max_weight_bytes)','if(bytes_>4ULL*1024*1024*1024)').replace('make_cuda_batch(','make_cuda_batch_scaled('),'scaled derivation')
        print('PASS: T4 SM75 Release, 12 commands, 24 CTest, 136 Python')
        f=d/'measurements';r=v.read(f/'attention.json');need(r['mode']=='formal' and not r['torch_cpu'],'S4 identity');att=v.audit_attention(r,f);need((att['measured'],att['warmup'],att['captured_values'],att['repeat_checked_values'])==(360,72,11010048,132120576),'S4 counts')
        for i,g in enumerate(r['groups']):
            if g['backend'].startswith('Torch'):need(v.read(f/f'attention_{i:02d}_torch.json')['times']==g['times_ns'],'Torch attention timing')
        print('PASS: S4 432 rounds, 11010048 captured values, original tolerance')
        r=v.read(f/'bpe.json')
        if any(not (v.DATA/n).is_file() for n in ('manifest.json','train.txt','train.offsets.tsv')):
            need(a.allow_missing_local,'original corpus required');print('PARTIAL: corpus bytes unavailable; checking frozen manifest pins and archived models/timings, not document roundtrips locally')
            with patch.object(v,'verify_train',return_value=frozen):bpe=v.audit_bpe(r,f)
        else:bpe=v.audit_bpe(r,f)
        need((bpe['measured'],bpe['warmup'])==(50,10),'S6 counts');print('PASS: S6 60 model artifacts, frozen DATA merge hashes and raw timing summaries')
        merges=v.MERGES
        if not merges.is_file():
            need(a.allow_missing_local,'original tokenizer required');merges=f/'bpe_00.tsv';need(v.file_sha(merges)==v.MERGES_SHA,'recovered exact tokenizer')
        r=v.read(f/'serving.json');need(r['torch']==v.read(f/'serving_torch.json'),'Torch raw report');serv=v.audit_serving(r,merges);need((serv['all_requests'],serv['all_tokens'],serv['baseline_decisions'],serv['equal_prefix_logits'])==(4608,33792,44,22528) and all(serv['identical_natural_cases']),'S7 counts')
        print('PASS: S7 48 waves, 4608 responses, 33792 IDs, 44 sampling decisions, 22528 equal-prefix logits')
        compiled=v.read(f/'compiled_status.json');need(compiled=={'status':'unavailable','compile_threads':1,'reason':'ValueError: worker exit -6'} and 'LLVM ERROR: Broken module found, compilation aborted!' in (f/'compiled_retry.txt').read_text(encoding='utf-8') and not (f/'compiled_worker.json').exists(),'compiled retry evidence');print('PASS: compiled retry failure archived; no accepted timing')
        checks=v.read(BASE/(P+'local_checks.json'));need(checks['source_sha256_lf']==v.source_pins() and checks['smoke_zip_sha256']==evidence[P+'local_smoke.zip'] and '100% tests passed, 0 tests failed out of 14' in checks['logs']['ctest'] and re.search(r'Ran 136 tests.*\n\nOK',checks['logs']['python']),'Linux checks')
        local=tmp/'local';local.mkdir()
        with zipfile.ZipFile(BASE/(P+'local_smoke.zip')) as z:checked_extract(z,local)
        for name,count in [('torch_cpu',4608),('windows_mode',3072)]:
            folder=local/name;ls=v.audit_attention(v.read(folder/'attention.json'),folder);need(ls['captured_values']==count,'Linux capture counts')
        err,_=v.capture_error((local/'f103b-long-torch.fp32').read_bytes(),(local/'f103b-long-cpu.fp32').read_bytes());need(err==checks['long_attention']['max_abs'],'Linux long attention')
        syn=BASE/'F08_T02_synthetic_merges.tsv';syntmp=tmp/'synthetic.tsv';syntmp.write_bytes(syn.read_bytes().replace(b'\r\n',b'\n'));sm=v.read_merges(syntmp);sx=v.audit_torch_server(v.read(local/'f103b-serving-local.json'),sm,v.expansions(sm),1,1,1);need(sx['measured_requests']==6 and sx['measured_tokens']==44,'local serving')
        print('PASS: Linux smoke captures, long attention, synthetic serving and regressions')
        terminal=(BASE/(P+'windows_terminal.txt')).read_text(encoding='utf-8');need('100% tests passed, 0 tests failed out of 15' in terminal and re.search(r'Ran 136 tests.*\n\nOK',terminal) and terminal.count("PASS S4: {'measured': 16, 'warmup': 8, 'captured_values': 3072, 'repeat_checked_values': 9216, 'max_abs': 0.0}")==2 and 'PASS: 321 files, complete frozen dependency closure' in terminal,'Windows terminal')
        w=BASE/(P+'windows');
        if w.is_dir():
            wr=v.read(w/'attention.json');need(wr['mode']=='smoke' and not wr['torch_cpu'],'Windows identity');ws=v.audit_attention(wr,w,a.build_dir);need((ws['measured'],ws['warmup'],ws['captured_values'],ws['repeat_checked_values'],ws['max_abs'])==(16,8,3072,9216,0.0),'Windows counts');print('PASS: Windows original captures, timings and executable hash')
        else:need(a.allow_missing_local,'Windows original directory required');print('PARTIAL: Windows original captures and executable not supplied locally')
        result=dict(task='F10-T03B',evidence_sha256=evidence,bundle_members_sha256=files,attention=att,bpe=bpe,serving=serv,compiled=compiled)
        if pin:need(all(result[k]==pin[k] for k in ('attention','bpe','serving','compiled')),'frozen summaries')
        if a.make_pin:v.save(BASE/(P+'validation.json'),result)
        print('F10-T03B validation complete'+(' (partial local audit only)' if a.allow_missing_local else ' (strict)'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-missing-local',action='store_true');p.add_argument('--make-pin',action='store_true');p.add_argument('--build-dir',type=Path,default=ROOT/'build');a=p.parse_args();need(not a.make_pin or a.allow_missing_local,'pin creation only in local audit mode');check(a)
if __name__=='__main__':main()
