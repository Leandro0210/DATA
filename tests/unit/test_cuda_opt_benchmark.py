import sys
import struct
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from benchmark_cuda_opt_inference import audit_rows, compare_capture, digest

class CudaOptBenchmarkTests(unittest.TestCase):
    def fixture(self):
        cfg=dict(vocab_size=3,n_layers=1,d_model=4,context=8,conv_width=1)
        ref=struct.pack('<6f',1,2,3,3,2,1)
        gpu=struct.pack('<6f',1.0001,2,3,3,2,1)
        opt=struct.pack('<6f',1.0002,2,3,3,2,1)
        cap=ref*3+gpu+opt
        rows=[]
        for r in range(2):
            for i in range(5):
                b=(r+i)%5;v=opt if b==4 else gpu if b==3 else ref;e,f=compare_capture(v,ref,3)
                rows.append(dict(prompt=1,backend=b,round=r,warmup=int(r==0),prefill_ns=10000 if r==0 else 100*(5-b),decode_ns=200*(5-b),position=2,cache_bytes=256,logits_verified=6,output_fnv64=digest(v),max_abs=e,max_tolerance_fraction=f))
        return rows,cap,[1],1,1,1,cfg
    def test_summary(self):
        r=audit_rows(*self.fixture());self.assertEqual(len(r),5);self.assertEqual(r[4]['prefill_ms']['speedup_vs_seq'],5)
        self.assertAlmostEqual(r[4]['decode_ms_per_token']['speedup_vs_mt2'],3);self.assertEqual(r[4]['decode_ms_per_token']['speedup_vs_naive'],2)
    def test_warmup_excluded(self):
        self.assertAlmostEqual(audit_rows(*self.fixture())[0]['prefill_ms']['median'],.0005)
    def test_digest_rejected(self):
        args=self.fixture();args[0][4]['output_fnv64']+=1
        with self.assertRaises(ValueError):audit_rows(*args)
    def test_metrics_rejected(self):
        args=self.fixture();args[0][3]['max_abs']=0
        with self.assertRaises(ValueError):audit_rows(*args)
    def test_capture_rejected(self):
        args=list(self.fixture());args[1]=args[1][:-1]
        with self.assertRaises(ValueError):audit_rows(*args)
    def test_argmax_rejected(self):
        with self.assertRaises(ValueError):compare_capture(struct.pack('<2f',1.0001,1),struct.pack('<2f',1,1.0001),2)
    def test_schedule_rejected(self):
        args=self.fixture();args[0][0],args[0][1]=args[0][1],args[0][0]
        with self.assertRaises(ValueError):audit_rows(*args)
