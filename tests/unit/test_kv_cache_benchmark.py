import sys,unittest,struct,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from benchmark_kv_cache import audit_rows,LABELS,digest

class KVCacheTests(unittest.TestCase):
    def fixture(self):
        c=dict(lengths=[2],runs=2,warmup=1,decode_steps=3,config=dict(vocab_size=3,n_layers=2,d_model=4,context=8,conv_width=2),backends=list(LABELS[:4]),expected_greedy=[2]*4)
        trace=struct.pack('<12f',*([0.,1.,2.]*4));cap=trace*4
        rows=[]
        for r in range(3):
            for i in range(4):
                k=(i+r)%4
                rows.append(dict(prompt=2,backend=k,round=r,warmup=int(r==0),prefill_ns=100,decode_ns=300*(1+k%2),position=5,cache_bytes=0 if k%2 else 544,logits_verified=12,output_fnv64=digest(trace),max_abs=0.,max_tolerance_fraction=0.))
        return rows,cap,c
    def test_summary(self):
        rows,cap,c=self.fixture();s=audit_rows(rows,cap,c);self.assertEqual(s[0]['speedup_vs_recompute']['decode_ms_per_token'],2);self.assertEqual(s[0]['processed_positions'],5);self.assertEqual(s[1]['processed_positions'],14);self.assertEqual(s[0]['positions_ratio'],2.8)
    def test_cache_bytes(self):
        rows,cap,c=self.fixture();rows[1]['cache_bytes']=544
        with self.assertRaises(Exception):audit_rows(rows,cap,c)
    def test_schedule(self):
        rows,cap,c=self.fixture();rows[0]['round']=1
        with self.assertRaises(Exception):audit_rows(rows,cap,c)
    def test_capture(self):
        rows,cap,c=self.fixture();cap=cap[:-1]
        with self.assertRaises(Exception):audit_rows(rows,cap,c)
    def test_greedy(self):
        rows,cap,c=self.fixture();c['expected_greedy']=[1]*4
        with self.assertRaises(Exception):audit_rows(rows,cap,c)
    def test_digest(self):
        rows,cap,c=self.fixture();rows[0]['output_fnv64']=0
        with self.assertRaises(Exception):audit_rows(rows,cap,c)
if __name__=='__main__':unittest.main()
