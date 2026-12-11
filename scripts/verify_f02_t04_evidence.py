"""Verify F02-T04 source snapshot and original experimental evidence (before later code changes)."""
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'docs/evidence'
M = json.loads((E / 'F02_T04_validation.json').read_text(encoding='utf-8'))
REF = '06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10'
NAMES = {'cpu_seq', 'cpu_mt_1', 'cpu_mt_2', 'cuda_naive', 'cuda_opt'}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify(name, expected):
    data = (ROOT / name).read_bytes()
    require(expected in (sha(data), sha(data.replace(b'\r\n', b'\n'))), 'Hash mismatch: ' + name)
    print('PASS:', name)

for key in ('expected_source_sha256_lf', 'tracked_evidence_sha256'):
    for name, expected in M[key].items():
        verify(name, expected)
require(sha((ROOT/'models/bpe/cpu_seq/merges.tsv').read_bytes()) == REF, 'Reference hash mismatch')
manifest_path = E/'F02_T04_colab/COLAB_BUNDLE_MANIFEST.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
require(len(manifest['files']) == 140 and manifest['base_git_head'] == M['base_git_head'], 'Bundle manifest mismatch')
for name, expected in M['expected_source_sha256_lf'].items():
    require(manifest['files'][name] == expected, 'Bundle source hash mismatch: '+name)
for name, runs, warm in [('F02_T04_colab_benchmark.json',10,1), ('F02_T04_colab/smoke_real.json',1,0)]:
    b = json.loads((E/name).read_text(encoding='utf-8'))
    require((b['runs'],b['warmup_per_configuration']) == (runs,warm), 'Run protocol mismatch')
    require(set(b['samples']) == set(b['warmups']) == set(b['statistics']) == NAMES, 'Configuration mismatch')
    require(len(b['order']) == runs+warm and all(len(x)==5 and set(x)==NAMES for x in b['order']), 'Order mismatch')
    require(b['source_sha256']==M['expected_source_sha256_lf'], 'Source mismatch')
    require(b['bundle_manifest_sha256']==sha(manifest_path.read_bytes().replace(b'\r\n',b'\n')), 'Manifest digest mismatch')
    require((b['input_train_sha256'],b['input_offsets_sha256'],b['merge_sha256'])==(M['input_train_sha256'],M['input_offsets_sha256'],REF),'Input/model mismatch')
    for backend, rows in b['samples'].items():
        require(len(rows)==runs and len(b['warmups'][backend])==warm, 'Sample count mismatch')
        for s in rows + b['warmups'][backend]:
            require((s['documents'],s['vocab_size'],s['merges'],s['input_tokens'],s['output_tokens'],s['merge_sha256'])==(64,1024,768,2575039,872312,REF), 'Correctness mismatch')
            require(s['backend']==('cpu_mt' if backend.startswith('cpu_mt') else backend), 'Wrong backend')
            if backend.startswith('cpu_mt'):
                require(s['workers']==int(backend.rsplit('_',1)[1]),'Wrong worker count')
        for metric, st in b['statistics'][backend].items():
            vals=[s[metric] for s in rows]
            calc={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'stdev':statistics.stdev(vals) if len(vals)>1 else 0}
            for field,base in [('speedup_vs_cpu_seq','cpu_seq'),('speedup_vs_cuda_naive','cuda_naive')]:
                if field in st: calc[field]=statistics.median(s[metric] for s in b['samples'][base])/calc['median']
            require(set(calc)==set(st) and all(math.isclose(v,st[k],rel_tol=1e-12,abs_tol=1e-12) for k,v in calc.items()), 'Statistics mismatch')
    print('PASS:', name, '- all samples and statistics')
for name in ['profile_data_bpe_cuda_cli.tsv','profile_data_bpe_cuda_opt_cli.tsv']:
    require(sha((E/'F02_T04_colab'/name).read_bytes().replace(b'\r\n',b'\n')) == REF,'Profile model mismatch')
    print('PASS:', name)
archive = ROOT/M['original_archive']
if archive.exists():
    require(sha(archive.read_bytes())==M['original_archive_sha256'],'Original archive mismatch')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and set(z.namelist())==set(M['original_members_sha256']),'Archive invalid')
        for name, expected in M['original_members_sha256'].items():
            require(sha(z.read(name))==expected, 'Original member mismatch: '+name)
    print('PASS: original ZIP and 24 members (including four binary profiles)')
else:
    print('NOTE: original archive absent locally; tracked evidence verified. Retrieve backup for binary profiles.')
print('F02-T04 validation complete')
