"""Train on frozen DATA-Small V1 train ranges only; preserve reproducible evidence."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/football_small_v1'
PIN = ROOT / 'docs/evidence/F01_T03_split_reported.json'

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify_train(root, pin):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest == json.loads(pin.read_text(encoding='utf-8')), 'frozen manifest mismatch')
    text, offsets = [(root / name).read_bytes() for name in ('train.txt', 'train.offsets.tsv')]
    for name, data in [('train.txt', text), ('train.offsets.tsv', offsets)]:
        require(digest(data) == manifest['files'][name], f'{name} hash mismatch')
    reader = csv.DictReader(io.StringIO(offsets.decode('utf-8')), delimiter='\t')
    require(reader.fieldnames == ['page_id','revision_id','start_byte','length_bytes','sha256'], 'offset header mismatch')
    pages, revisions, end, total = [], set(), 0, 0
    for row in reader:
        page, rev = int(row['page_id']), int(row['revision_id'])
        start, length = int(row['start_byte']), int(row['length_bytes'])
        require(page > 0 and rev > 0 and page not in pages and rev not in revisions, 'duplicate/invalid IDs')
        require(start == (end+2 if pages else 0) and length > 0 and start+length <= len(text), 'invalid offsets')
        require(not pages or text[end:start] == b'\n\n', 'invalid separator')
        piece = text[start:start+length]
        piece.decode('utf-8')
        require(digest(piece) == row['sha256'], 'document hash mismatch')
        pages.append(page); revisions.add(rev); end = start+length; total += length
    stats = manifest['splits']['train']
    require(pages == stats['page_ids'] and len(pages) == stats['documents'], 'train document IDs mismatch')
    require(end == len(text) == stats['file_bytes'] and total == stats['text_bytes'], 'train byte count mismatch')
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=ROOT / 'build' / ('data_bpe_cli.exe' if os.name=='nt' else 'data_bpe_cli'))
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/bpe/cpu_seq')
    parser.add_argument('--verify-repeat', action='store_true', help='repeat training and compare exact merge file bytes')
    args = parser.parse_args()
    m = verify_train(DATA, PIN)
    out = args.out.resolve()
    require(out != DATA and DATA not in out.parents and out not in DATA.parents, 'output must not overlap dataset')
    require(not out.exists(), 'output directory already exists; choose a new --out to preserve evidence')
    out.parent.mkdir(parents=True, exist_ok=True)
    exe = args.exe.resolve()
    require(exe.is_file(), f'compiled executable missing: {exe}')
    with tempfile.TemporaryDirectory(prefix='bpe_seq_', dir=out.parent) as tmp:
        temp = Path(tmp)
        def run(name):
            start=time.perf_counter()
            p=subprocess.run([str(exe),'train',str(DATA/'train.txt'),str(DATA/'train.offsets.tsv'),'1024',str(temp/name)],check=True,capture_output=True,text=True)
            result=json.loads(p.stdout)
            result['subprocess_wall_seconds']=time.perf_counter()-start
            require(result['merges']==768 and result['vocab_size']==1024, 'incomplete vocabulary')
            require(result['documents']==m['splits']['train']['documents'] and result['input_tokens']==m['splits']['train']['text_bytes'], 'training input mismatch')
            return result
        result=run('merges.tsv')
        model=(temp/'merges.tsv').read_bytes()
        repeat=None
        if args.verify_repeat:
            repeat=run('repeat.tsv')
            require((temp/'repeat.tsv').read_bytes()==model, 'determinism mismatch')
            (temp/'repeat.tsv').unlink()
        result.update({'schema_version':1,'input_train_sha256':m['files']['train.txt'], 'input_offsets_sha256':m['files']['train.offsets.tsv'], 'merge_sha256':digest(model), 'compression_ratio_bytes_per_token':result['input_tokens']/result['output_tokens'], 'repeat_verified':repeat is not None, 'repeat_metrics':repeat})
        (temp/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        out.mkdir(exist_ok=False)
        for name in ('merges.tsv','report.json'):
            os.replace(temp/name,out/name)
    print(json.dumps(result,indent=2))
    print('Output:',out)

if __name__ == '__main__':
    main()
