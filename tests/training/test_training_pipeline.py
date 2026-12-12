import hashlib
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import training_data as d
import train_transformer as t

class TestWindows(unittest.TestCase):
    def test_exact_rank_mapping(self):
        w=d.Windows([(0,4),(4,1),(5,5)],3)
        self.assertEqual(w.total,3);self.assertEqual([w.locate(i) for i in range(3)],[0,5,6])
    def test_last_valid_position(self):
        w=d.Windows([(0,257)],256);self.assertEqual(w.total,1);self.assertEqual(w.locate(0),0)
    def test_invalid_ranges(self):
        for ranges,c in [([(1,3)],2),([(0,3),(2,4)],2),([(0,0)],2),([(0,3)],3),([(0,4)],0)]:
            with self.assertRaises(ValueError):d.Windows(ranges,c)
    def test_rng_replay(self):
        w=d.Windows([(0,9),(9,21)],4);r=random.Random(1337);state=r.getstate();a=w.sample(r,100);r.setstate(state);self.assertEqual(a,w.sample(r,100));self.assertTrue(all(s+4<9 or 9<=s and s+4<30 for s in a))
    def test_invalid_rank(self):
        w=d.Windows([(0,6)],3)
        for i in (-1,3):
            with self.assertRaises(ValueError):w.locate(i)
    def test_lr(self):
        c={'warmup':2,'steps':10,'lr':.001,'min_lr':.0001};self.assertAlmostEqual(t.lr_at(0,c),.0005);self.assertAlmostEqual(t.lr_at(1,c),.001);self.assertAlmostEqual(t.lr_at(10,c),.0001)

class TestSplit(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        blob=struct.pack('<9H',0,1,2,3,4,5,6,7,8)
        offsets=('\t'.join(d.HEADER)+'\n'+f'1\t2\t0\t4\tunused\t{d.sha(blob[:8])}\n'+f'3\t4\t4\t5\tunused\t{d.sha(blob[8:])}\n').encode()
        self.blob=blob;self.offsets=offsets
        (self.root/'train.bin').write_bytes(blob);(self.root/'train.offsets.tsv').write_bytes(offsets)
        self.manifest={'vocab_size':1024,'files':{'train.bin':d.sha(blob),'train.offsets.tsv':d.sha(offsets)},'splits':{'train':{'tokens':9,'binary_bytes':18,'documents':2}}}
    def test_split(self):
        s=d.TokenSplit(self.root,self.manifest,'train',3);self.assertEqual(s.windows.total,3);self.assertEqual(list(s.tokens),list(range(9)))
    def test_corruption(self):
        (self.root/'train.bin').write_bytes(self.blob+b'\0\0')
        with self.assertRaises(ValueError):d.TokenSplit(self.root,self.manifest,'train',3)
    def test_document_digest(self):
        b=self.offsets.replace(d.sha(self.blob[:8]).encode(),b'0'*64);(self.root/'train.offsets.tsv').write_bytes(b);self.manifest['files']['train.offsets.tsv']=d.sha(b)
        with self.assertRaises(ValueError):d.TokenSplit(self.root,self.manifest,'train',3)
    def test_test_reserved(self):
        with self.assertRaises(ValueError):d.TokenSplit(self.root,self.manifest,'test',3)
    def test_batch_shift(self):
        try:import torch
        except ImportError:self.skipTest('torch required')
        s=d.TokenSplit(self.root,self.manifest,'train',3);x,y=s.batch(random.Random(11),32,'cpu');self.assertEqual(tuple(x.shape),(32,3));self.assertTrue(torch.equal(x[:,1:],y[:,:-1]));self.assertTrue(all(a in ([0,1,2],[4,5,6],[5,6,7]) for a in x.tolist()))

class TestTrainer(unittest.TestCase):
    def test_resume_smoke(self):
        try:import torch
        except ImportError:self.skipTest('torch required')
        class Tiny(torch.nn.Module):
            def __init__(self,cfg):
                super().__init__(); self.emb=torch.nn.Embedding(16,8);self.fc=torch.nn.Linear(8,16)
            def forward(self,x,y):
                logits=self.fc(self.emb(x));return logits,torch.nn.functional.cross_entropy(logits.reshape(-1,16),y.reshape(-1))
            def num_parameters(self):return sum(p.numel() for p in self.parameters())
        class Split:
            tokens=list(range(16));windows=SimpleNamespace(total=12)
            def batch(self,rng,batch,device):
                x=torch.tensor([[rng.randrange(16) for _ in range(4)] for _ in range(batch)],device=device);return x,(x+1)%16
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=json.loads(t.CONFIG.read_text());cfg['model']['context']=4;config=root/'cfg.json';config.write_text(json.dumps(cfg))
            a=SimpleNamespace(smoke=True,cpu_threads=1,device='cpu',data=root,out=root/'split',resume=False,stop_after=2)
            with patch.object(t,'CONFIG',config),patch.object(t,'load_model',return_value=SimpleNamespace(TinyLLM=Tiny,Config=lambda **kw:kw)),patch.object(t,'load_data',return_value=(Split(),Split(),'synthetic')):
                self.assertEqual(t.run(a)['completed_steps'],2);a.resume=True;a.stop_after=None;self.assertEqual(t.run(a)['completed_steps'],4)
                a.out=root/'full';a.resume=False;t.run(a)
                one=torch.load(root/'split/ckpt.pt',weights_only=True);two=torch.load(root/'full/ckpt.pt',weights_only=True)
                self.assertTrue(all(torch.equal(one['model'][k],two['model'][k]) for k in one['model']))
                self.assertEqual(one['rng'],two['rng']);self.assertEqual(one['best_step'],two['best_step']);self.assertEqual(len(one['history']),2)

if __name__=='__main__':unittest.main()
