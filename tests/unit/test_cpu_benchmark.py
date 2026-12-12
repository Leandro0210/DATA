import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from benchmark_cpu_inference import WORKERS, audit_rows, percentile, parse_csv

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(n_layers=2,d_model=32,context=32,conv_width=4,vocab_size=1024)
        self.rows=[dict(prompt=8,workers=WORKERS[(i+r)%6],round=r,warmup=int(r==0),prefill_ns=1000,decode_ns=2000,position=12,cache_bytes=17152,logits_verified=5120,output_fnv64=123) for r in range(3) for i in range(6)]
    def audit(self):return audit_rows(self.rows,[8],2,1,4,self.cfg)
    def test_summary(self):
        a=self.audit();self.assertEqual(len(a),6);self.assertEqual(a[0]['decode_ms_per_token']['median'],.0005);self.assertEqual(a[1]['prefill_ms']['efficiency_vs_mt1'],1);self.assertEqual(a[-1]['prefill_ms']['efficiency_vs_mt1'],1/16)
    def test_percentile(self):self.assertAlmostEqual(percentile([1,2,3],.95),2.9)
    def test_warmup_excluded(self):
        self.rows[0]['prefill_ns']=10000000;self.assertEqual(self.audit()[0]['prefill_ms']['median'],.001)
    def test_reject_corruption(self):
        for key,value in [('position',13),('cache_bytes',0),('decode_ns',0),('output_fnv64',124),('workers',99),('warmup',0),('logits_verified',0)]:
            old=self.rows[0][key];self.rows[0][key]=value
            with self.assertRaises(Exception):self.audit()
            self.rows[0][key]=old
    def test_reject_missing(self):
        self.rows.pop()
        with self.assertRaises(Exception):self.audit()
    def test_reject_schema(self):
        with self.assertRaises(Exception):parse_csv('a,b\n1,2\n')

if __name__=='__main__':unittest.main()
