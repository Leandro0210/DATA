import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import export_bpe_dataset as e

MODEL=b'id\tleft\tright\tcount\n256\t97\t97\t4\n257\t195\t179\t2\n258\t97\t98\t1\n'
EXE=Path(os.environ.get('DATA_BPE_CODEC',str(ROOT/'build'/('data_bpe_codec.exe' if os.name=='nt' else 'data_bpe_codec')))).resolve()

class TestExport(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
        self.model=self.root/'model.tsv'; self.model.write_bytes(MODEL)
        self.assertTrue(EXE.is_file(),f'compile data_bpe_codec first: {EXE}')
    def run_cli(self,*args,ok=True):
        p=subprocess.run([str(EXE),*map(str,args)],capture_output=True,text=True)
        self.assertEqual(p.returncode==0,ok,p.stderr); return p
    def fixture(self,split,docs):
        text=b'\n\n'.join(x[2] for x in docs); lines=['\t'.join(e.BYTE_HEADER)]; start=0
        for p,r,d in docs:
            lines.append(f'{p}\t{r}\t{start}\t{len(d)}\t{e.digest(d)}'); start+=len(d)+2
        offsets=('\n'.join(lines)+'\n').encode(); (self.root/f'{split}.txt').write_bytes(text); (self.root/f'{split}.offsets.tsv').write_bytes(offsets)
        return text,offsets
    def test_prompt_overlap_utf8_all_bytes(self):
        data=b'aaaaa '+ 'fútbol, selección, ñ'.encode()+bytes(range(256)); source=self.root/'prompt'; source.write_bytes(data); binary=self.root/'prompt.bin'; decoded=self.root/'decoded'
        self.run_cli('encode',self.model,source,binary); self.assertEqual(binary.read_bytes()[:6],struct.pack('<3H',256,256,97))
        self.run_cli('decode',self.model,binary,decoded); self.assertEqual(decoded.read_bytes(),data)
    def test_empty_prompt(self):
        source=self.root/'empty'; source.write_bytes(b''); binary=self.root/'encoded'; decoded=self.root/'decoded'
        self.run_cli('encode',self.model,source,binary); self.run_cli('decode',self.model,binary,decoded); self.assertEqual(binary.read_bytes(),b''); self.assertEqual(decoded.read_bytes(),b'')
    def test_binary_rejects_odd_and_unknown(self):
        for i,blob in enumerate((b'\x01',struct.pack('<H',259))):
            f=self.root/f'bad{i}'; f.write_bytes(blob); out=self.root/f'out{i}'; self.run_cli('decode',self.model,f,out,ok=False); self.assertFalse(out.exists())
    def test_no_overwrite(self):
        f=self.root/'input'; f.write_bytes(b'ab'); out=self.root/'out'; out.write_bytes(b'old'); self.run_cli('encode',self.model,f,out,ok=False); self.assertEqual(out.read_bytes(),b'old')
    def test_corpus_boundaries_and_offsets(self):
        docs=[(1,11,b'a'),(2,22,b'b'),(3,33,b'aaaaa'),(4,44,'ó'.encode())]; text,offsets=self.fixture('train',docs)
        out=self.root/'out'; r=self.run_cli('corpus',self.model,self.root/'train.txt',self.root/'train.offsets.tsv',out)
        metrics=json.loads(r.stdout); self.assertEqual(metrics['lengths'],[1,1,3,1]); self.assertEqual(out.read_bytes(),struct.pack('<6H',97,98,256,256,97,257)); self.assertEqual(e.read_documents(text,offsets),docs)
        self.assertIn(b'4\t44\t5\t1',e.audit_binary(out.read_bytes(),metrics['lengths'],docs,e.expansions(MODEL)))
    def test_corrupt_source_or_model(self):
        text,offsets=self.fixture('train',[(1,11,b'a'),(2,22,b'b')]); self.assertRaises(RuntimeError,e.read_documents,b'x'+text[1:],offsets)
        self.assertRaises(RuntimeError,e.expansions,MODEL+b'259\t259\t1\t1\n')
    def test_corrupt_token_bytes(self):
        docs=[(1,11,b'a')]; v=e.expansions(MODEL)
        for blob,lens in [(b'\x61',[1]),(struct.pack('<H',98),[1]),(struct.pack('<H',1023),[1]),(struct.pack('<H',97),[0])]: self.assertRaises(RuntimeError,e.audit_binary,blob,lens,docs,v)
    def test_end_to_end_deterministic_and_verify(self):
        docs={'train':[(1,11,b'aaaaa'),(2,22,b'ab')],'val':[(3,33,'ó'.encode())],'test':[(4,44,b'b')]}; files={}
        for s,d in docs.items():
            text,offsets=self.fixture(s,d); files[f'{s}.txt']=e.digest(text); files[f'{s}.offsets.tsv']=e.digest(offsets)
        attr=b'fixture attribution\n'; (self.root/'ATTRIBUTION.txt').write_bytes(attr); files['ATTRIBUTION.txt']=e.digest(attr)
        inputs=({'files':files},MODEL,{'output_tokens':4},e.expansions(MODEL),docs)
        with patch.object(e,'DATA',self.root):
            a,b=self.root/'export1',self.root/'export2'; m=e.export(a,EXE,inputs); self.assertEqual(m,e.export(b,EXE,inputs)); self.assertEqual(m,e.verify(a,inputs)); self.assertEqual(m['splits']['train']['tokens'],4)
            self.assertEqual((a/'manifest.json').read_bytes(),(b/'manifest.json').read_bytes()); self.assertRaises(RuntimeError,e.export,a,EXE,inputs)
            (a/'train.bin').write_bytes(b'\x00'*8); self.assertRaises(RuntimeError,e.verify,a,inputs)

if __name__=='__main__': unittest.main()
