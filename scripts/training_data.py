"""Frozen token dataset and document-aware sampling for DATA."""
import bisect
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import struct
from array import array
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/football_small_v1_tokens'
PIN = ROOT / 'docs/evidence/F02_T05_export_reported.json'
HEADER = ['page_id','revision_id','start_token','length_tokens','source_sha256','token_sha256']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def check_manifest(root=DATA, pin=PIN):
    raw = (root/'manifest.json').read_bytes()
    evidence = json.loads(pin.read_text(encoding='utf-8'))
    manifest = json.loads(raw)
    require(manifest == evidence['manifest'], 'frozen manifest mismatch')
    require(manifest['dtype']=='uint16' and manifest['byte_order']=='little' and manifest['layout']=='flat, no header' and manifest['vocab_size']==1024, 'invalid token format')
    require(manifest['files']['merges.tsv']==manifest['merge_sha256'], 'model mismatch')
    for name in ('merges.tsv','ATTRIBUTION.txt'):
        require(sha((root/name).read_bytes())==manifest['files'][name], f'{name} hash mismatch')
    return manifest, sha(raw)

class Windows:
    """A bijection between uniform ranks and legal start offsets."""
    def __init__(self, ranges, context):
        require(type(context) is int and context>0, 'invalid context')
        self.context=context
        self.starts=[]; self.ends=[]; self.total=0
        end=0
        for start,length in ranges:
            require(type(start) is int and type(length) is int and start==end and length>0, 'invalid ranges')
            end=start+length
            count=max(0,length-context)
            if count:
                self.starts.append(start); self.total+=count; self.ends.append(self.total)
        require(self.total>0,'no valid context + target windows')
        self.token_count=end
    def locate(self, rank):
        require(type(rank) is int and 0<=rank<self.total,'window rank outside dataset')
        i=bisect.bisect_right(self.ends,rank)
        return self.starts[i]+rank-(self.ends[i-1] if i else 0)
    def sample(self, rng, batch):
        require(type(batch) is int and batch>0,'invalid batch')
        return [self.locate(rng.randrange(self.total)) for _ in range(batch)]

class TokenSplit:
    def __init__(self, root, manifest, name, context):
        require(name in ('train','val'), 'test is reserved for final evaluation')
        self.name=name
        blob=(root/f'{name}.bin').read_bytes(); offsets=(root/f'{name}.offsets.tsv').read_bytes()
        for key,b in ((f'{name}.bin',blob),(f'{name}.offsets.tsv',offsets)):
            require(sha(b)==manifest['files'][key],f'{key} hash mismatch')
        require(len(blob)>0 and len(blob)%2==0,'invalid binary length')
        self.tokens=array('H'); self.tokens.frombytes(blob)
        require(self.tokens.itemsize==2,'unsupported uint16 size')
        if sys.byteorder!='little': self.tokens.byteswap()
        require(max(self.tokens)<manifest['vocab_size'],'out-of-vocabulary ID')
        rows=csv.DictReader(io.StringIO(offsets.decode('ascii')),delimiter='\t')
        require(rows.fieldnames==HEADER,'invalid offset header')
        ranges=[]; self.pages=set(); self.revisions=set(); end=0
        for row in rows:
            require(None not in row and all(v is not None for v in row.values()),'bad offset row')
            page,rev,start,length=(int(row[k]) for k in HEADER[:4])
            require(page>0 and rev>0 and page not in self.pages and rev not in self.revisions,'invalid document identity')
            require(start==end and length>0 and start+length<=len(self.tokens),'invalid token range')
            require(sha(blob[2*start:2*(start+length)])==row['token_sha256'],'document token hash mismatch')
            self.pages.add(page); self.revisions.add(rev); ranges.append((start,length)); end=start+length
        stats=manifest['splits'][name]
        require(end==len(self.tokens)==stats['tokens'] and len(blob)==stats['binary_bytes'] and len(ranges)==stats['documents'],'split counts mismatch')
        self.windows=Windows(ranges,context)
        if context==256: require(self.windows.total==stats['windows_context_256'],'window count mismatch')
    def batch(self, rng, batch, device):
        import torch
        c=self.windows.context
        starts=self.windows.sample(rng,batch)
        seq=torch.tensor([list(self.tokens[s:s+c+1]) for s in starts],dtype=torch.long,device=device)
        return seq[:,:-1].contiguous(),seq[:,1:].contiguous()

def load_data(root=DATA, pin=PIN, context=256):
    m,h=check_manifest(root,pin)
    train,val=(TokenSplit(root,m,s,context) for s in ('train','val'))
    require(not(train.pages&val.pages or train.revisions&val.revisions),'train/val identity overlap')
    return train,val,h
