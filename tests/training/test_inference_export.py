import importlib.util, math, struct, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from export_inference import BASE,header,layout,audit_weights,compare,checkpoint
TORCH=importlib.util.find_spec('torch') is not None

class TestTLLM(unittest.TestCase):
    def test_header(self):
        self.assertEqual(struct.unpack('<4sI7i',header(BASE)),(b'TLLM',1,1024,256,6,4,256,4,0))
    def test_layout(self):
        spec=list(layout(BASE));self.assertEqual(len(spec),100);self.assertEqual(sum(math.prod(s) for _,s in spec),5077504);self.assertEqual(spec[8],('blocks.0.attn.qkv.weight',(768,256)));self.assertEqual(spec[-1],('ln_f.bias',(256,)))
    def test_invalid_config(self):
        for bad in ({**BASE,'n_heads':3},{**BASE,'window':257},{**BASE,'context':0}):
            with self.assertRaises(ValueError):header(bad)
    def test_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'bad.pt';p.write_bytes(b'not a checkpoint')
            if TORCH:
                with self.assertRaisesRegex(ValueError,'hash mismatch'):checkpoint(p)
            else: self.skipTest('torch required')
    @unittest.skipUnless(TORCH,'torch required')
    def test_tensor_audit(self):
        import torch
        cfg=dict(vocab_size=16,d_model=8,n_layers=1,n_heads=2,context=8,conv_width=4,window=0)
        state={n:torch.arange(math.prod(s),dtype=torch.float32).reshape(s) for n,s in layout(cfg)}
        raw=header(cfg)+b''.join(t.numpy().astype('<f4').tobytes() for t in state.values())
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'w.bin';p.write_bytes(raw);a=audit_weights(p,cfg,state);self.assertEqual(a['bytes'],len(raw))
            for corrupt in (raw[:-1],raw+b'x',raw[:36]+bytes([raw[36]^1])+raw[37:]):
                p.write_bytes(corrupt)
                with self.assertRaises(ValueError):audit_weights(p,cfg,state)
    @unittest.skipUnless(TORCH,'torch required')
    def test_logit_tolerance(self):
        import torch
        self.assertAlmostEqual(compare(torch.tensor([0.,1.]),torch.tensor([.0001,1.]))['max_abs'],.0001,places=7)
        with self.assertRaises(ValueError):compare(torch.tensor([.01]),torch.tensor([0.]))
        with self.assertRaises(ValueError):compare(torch.tensor([float('nan')]),torch.tensor([0.]))
if __name__=='__main__':unittest.main()
