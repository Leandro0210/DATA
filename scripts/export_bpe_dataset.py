"""Export frozen DATA-Small V1 as flat little-endian uint16 arrays, no retraining."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from train_bpe_cpu import ROOT, DATA, PIN, digest, require

MODEL = ROOT / 'models/bpe/cpu_seq/merges.tsv'
REPORT = ROOT / 'docs/evidence/F02_T01_cpu_seq_reported.json'
OUT = ROOT / 'data/processed/football_small_v1_tokens'
SPLITS = ('train', 'val', 'test')
BYTE_HEADER = ['page_id', 'revision_id', 'start_byte', 'length_bytes', 'sha256']
TOKEN_HEADER = ['page_id', 'revision_id', 'start_token', 'length_tokens', 'source_sha256', 'token_sha256']
MODEL_SHA = '06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10'


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + '\n').encode('utf-8')


def expansions(model):
    rows = csv.DictReader(io.StringIO(model.decode('ascii')), delimiter='\t')
    require(rows.fieldnames == ['id', 'left', 'right', 'count'], 'model header mismatch')
    vocab = [bytes([i]) for i in range(256)]
    seen = set()
    for r in rows:
        require(None not in r and all(x is not None for x in r.values()), 'invalid model row')
        i, a, b, count = (int(r[k]) for k in ('id', 'left', 'right', 'count'))
        require(i == len(vocab) and i < 1024 and 0 <= a < i and 0 <= b < i and count > 0 and (a,b) not in seen, 'invalid merge')
        # Frozen production model has short expansions; reject pathological inputs.
        require(len(vocab[a]) + len(vocab[b]) <= 1_000_000, 'token expansion too large')
        vocab.append(vocab[a]+vocab[b]); seen.add((a,b))
    return vocab


def read_documents(text, offsets):
    rows = csv.DictReader(io.StringIO(offsets.decode('utf-8')), delimiter='\t')
    require(rows.fieldnames == BYTE_HEADER, 'byte offsets header mismatch')
    docs, pages, revs, end = [], set(), set(), 0
    for r in rows:
        require(None not in r and all(v is not None for v in r.values()), 'invalid byte offset row')
        page, rev, start, length = (int(r[k]) for k in BYTE_HEADER[:4])
        require(page > 0 and rev > 0 and page not in pages and rev not in revs, 'duplicate/invalid IDs')
        require(start == (end+2 if docs else 0) and length > 0 and start+length <= len(text), 'invalid source range')
        require(not docs or text[end:start] == b'\n\n', 'invalid separator')
        piece = text[start:start+length]; piece.decode('utf-8')
        require(digest(piece) == r['sha256'], 'source document hash mismatch')
        docs.append((page, rev, piece)); pages.add(page); revs.add(rev); end = start+length
    require(docs and end == len(text), 'incomplete source coverage')
    return docs


def frozen_inputs():
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    require(manifest == json.loads(PIN.read_text(encoding='utf-8')), 'frozen manifest mismatch')
    require(len(manifest['files']) == 11, 'unexpected file count')
    for name, sha in manifest['files'].items():
        require(digest((DATA/name).read_bytes()) == sha, f'corrupted source: {name}')
    model = MODEL.read_bytes(); report = json.loads(REPORT.read_text(encoding='utf-8'))
    require(digest(model) == report['merge_sha256'] == MODEL_SHA and report['repeat_verified'] is True, 'frozen model mismatch')
    require(report['input_train_sha256'] == manifest['files']['train.txt'] and report['input_offsets_sha256'] == manifest['files']['train.offsets.tsv'], 'model training provenance mismatch')
    vocab = expansions(model); require(len(vocab) == 1024, 'expected 1024 tokens')
    all_docs, pages, revs = {}, set(), set()
    for split in SPLITS:
        text = (DATA/f'{split}.txt').read_bytes()
        docs = read_documents(text, (DATA/f'{split}.offsets.tsv').read_bytes()); stats = manifest['splits'][split]
        require([p for p,_,_ in docs] == stats['page_ids'] and len(docs)==stats['documents'], 'document list mismatch')
        require(sum(len(d) for _,_,d in docs)==stats['text_bytes'] and len(text)==stats['file_bytes'], 'source size mismatch')
        for p,r,_ in docs:
            require(p not in pages and r not in revs, 'cross-split identity overlap'); pages.add(p); revs.add(r)
        all_docs[split]=docs
    require(len(pages)==manifest['documents'] and sum(len(d) for docs in all_docs.values() for _,_,d in docs)==manifest['text_bytes'], 'corpus totals mismatch')
    return manifest, model, report, vocab, all_docs


def audit_binary(blob, lengths, docs, vocab):
    require(len(lengths)==len(docs) and all(type(n) is int and n>0 for n in lengths), 'invalid token lengths')
    require(len(blob)==2*sum(lengths), 'binary length mismatch')
    lines = ['\t'.join(TOKEN_HEADER)]; start=0
    for (p,r,original),n in zip(docs,lengths):
        piece=blob[2*start:2*(start+n)]
        # Independent byte decoder, explicit LE, validates actual serialized bytes.
        tokens = [t for (t,) in struct.iter_unpack('<H',piece)]
        require(all(t<len(vocab) for t in tokens),'out-of-vocabulary token')
        decoded=b''.join(vocab[t] for t in tokens)
        require(decoded == original, f'round-trip mismatch: page {p}')
        lines.append('\t'.join(map(str,(p,r,start,n,digest(original),digest(piece)))))
        start+=n
    return ('\n'.join(lines)+'\n').encode('ascii')


def manifest_for(out, source, model, report, vocab, docs_by_split, lengths_by_split):
    require((out/'merges.tsv').read_bytes()==model, 'exported model mismatch')
    require(digest((out/'ATTRIBUTION.txt').read_bytes())==source['files']['ATTRIBUTION.txt'], 'attribution mismatch')
    stats={}; files=['merges.tsv','ATTRIBUTION.txt']
    for split in SPLITS:
        docs=docs_by_split[split]; lengths=lengths_by_split[split]; blob=(out/f'{split}.bin').read_bytes()
        offsets=audit_binary(blob,lengths,docs,vocab)
        require((out/f'{split}.offsets.tsv').read_bytes()==offsets, f'{split} token offsets mismatch')
        n=sum(lengths); size=sum(len(d) for _,_,d in docs)
        stats[split]={'documents':len(docs),'source_bytes':size,'tokens':n,'binary_bytes':len(blob),'bytes_per_token':size/n,'roundtrip_documents':len(docs),'min_document_tokens':min(lengths),'max_document_tokens':max(lengths),'windows_context_256':sum(max(0,x-256) for x in lengths)}
        files += [f'{split}.bin',f'{split}.offsets.tsv']
    require(stats['train']['tokens']==report['output_tokens'], 'train token count differs from frozen BPE training')
    return {'schema_version':1,'stage':'frozen BPE dataset export','dtype':'uint16','byte_order':'little','layout':'flat, no header','boundary_policy':'encode independently by document; exclude source LF LF separators; concatenate tokens; offsets in token units; F03 must constrain sampled context+target to one document','vocab_size':len(vocab),'merges':len(vocab)-256,'merge_sha256':digest(model),'source_files':source['files'],'splits':stats,'files':{name:digest((out/name).read_bytes()) for name in files}}


def verify(out, inputs):
    source,model,report,vocab,docs=inputs
    require(set(p.name for p in out.iterdir())=={'manifest.json','report.json','merges.tsv','ATTRIBUTION.txt',*[f'{s}.{ext}' for s in SPLITS for ext in ('bin','offsets.tsv')]},'unexpected output files')
    lengths={}
    for split in SPLITS:
        rows=csv.DictReader(io.StringIO((out/f'{split}.offsets.tsv').read_text(encoding='utf-8')),delimiter='\t')
        require(rows.fieldnames==TOKEN_HEADER,'invalid token offsets header'); lengths[split]=[int(r['length_tokens']) for r in rows]
    actual=manifest_for(out,source,model,report,vocab,docs,lengths)
    require(actual==json.loads((out/'manifest.json').read_text(encoding='utf-8')),'export manifest mismatch')
    timing=json.loads((out/'report.json').read_text(encoding='utf-8'))
    require(timing['manifest_sha256']==digest((out/'manifest.json').read_bytes()),'report manifest mismatch')
    return actual


def export(out, exe, inputs):
    source,model,report,vocab,docs=inputs
    require(exe.is_file(),f'codec missing: {exe}'); require(not out.exists(),'output exists; use --verify-only or a new --out')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='token_export_',dir=out.parent) as t:
        tmp=Path(t); (tmp/'merges.tsv').write_bytes(model); (tmp/'ATTRIBUTION.txt').write_bytes((DATA/'ATTRIBUTION.txt').read_bytes())
        lengths={}; timings={}
        for split in SPLITS:
            start=time.perf_counter(); r=subprocess.run([str(exe),'corpus',str(tmp/'merges.tsv'),str(DATA/f'{split}.txt'),str(DATA/f'{split}.offsets.tsv'),str(tmp/f'{split}.bin')],check=True,capture_output=True,text=True); wall=time.perf_counter()-start
            result=json.loads(r.stdout); lens=result['lengths']; lengths[split]=lens; nbytes=sum(len(d) for _,_,d in docs[split]); seconds=result['encode_seconds']
            require(result['input_bytes']==nbytes and result['output_tokens']==sum(lens) and math.isfinite(seconds) and seconds>=0,'codec metrics mismatch')
            start=time.perf_counter(); offsets=audit_binary((tmp/f'{split}.bin').read_bytes(),lens,docs[split],vocab); verify_seconds=time.perf_counter()-start
            (tmp/f'{split}.offsets.tsv').write_bytes(offsets)
            timings[split]={'encode_seconds':seconds,'subprocess_wall_seconds':wall,'roundtrip_validation_seconds':verify_seconds,'encode_bytes_per_second':nbytes/seconds if seconds>0 else None}
        manifest=manifest_for(tmp,source,model,report,vocab,docs,lengths); (tmp/'manifest.json').write_bytes(json_bytes(manifest))
        result={'schema_version':1,'manifest_sha256':digest((tmp/'manifest.json').read_bytes()),'codec_sha256':digest(exe.read_bytes()),'timing_scope':'single diagnostic pass; encode_seconds excludes I/O and model loading; roundtrip validation includes Python decoding and per-document hashes','timings':timings}
        (tmp/'report.json').write_bytes(json_bytes(result)); verify(tmp,inputs)
        out.mkdir(exist_ok=False)
        for p in tmp.iterdir(): os.replace(p,out/p.name)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--exe',type=Path,default=ROOT/'build'/('data_bpe_codec.exe' if os.name=='nt' else 'data_bpe_codec'));p.add_argument('--out',type=Path,default=OUT);p.add_argument('--verify-only',action='store_true');a=p.parse_args();out=a.out.resolve()
    require(out!=DATA and DATA not in out.parents and out not in DATA.parents,'output overlaps frozen dataset')
    inputs=frozen_inputs(); result=verify(out,inputs) if a.verify_only else export(out,a.exe.resolve(),inputs)
    print(json.dumps(result,indent=2)); print('PASS: all documents reconstructed exactly; train matches frozen BPE token count'); print('Output:',out)

if __name__=='__main__': main()
