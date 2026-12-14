import copy,struct,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import benchmark_unified as u

class UnifiedBenchmarkTests(unittest.TestCase):
    def fixture(self):
        c=dict(mode='smoke',model='tiny_random',lengths=[1],warmup=1,runs=1,steps=1,config=dict(vocab_size=2,n_layers=1,d_model=2,context=3,conv_width=2),token_ids=[0,1],seed=1337,artifact_sha256={},timing=u.TIMING)
        data=struct.pack('<4f',2,1,3,2);cap=data*2;rows=[]
        for j in range(2):
            for i in range(2):
                k=(i+j)%2;rows.append(dict(prompt=1,backend=k,round=j,warmup=int(j==0),prefill_ns=100+k,decode_ns=200+k,position=2,cache_bytes=56,logits_verified=4,output_fnv64=u.digest(data),max_abs=0.,max_tolerance_fraction=0.))
        r=dict(task='F10-T01',schema_version=1,**c,source_sha256_lf={},capture_sha256=u.sha(cap),environment=dict(cmake=dict(USE_CUDA='OFF',CMAKE_BUILD_TYPE='Release')),cpp_labels=list(u.CPP[:2]),cpp_rows=rows,torch_requested=False,torch={})
        return c,r,cap
    def audit(self,c,r,cap):
        with patch.object(u,'controls',return_value=c),patch.object(u,'source_pins',return_value={}):return u.audit(r,cap)
    def test_counts(self):
        c,r,cap=self.fixture();s=self.audit(c,r,cap);self.assertEqual((s['measured_runs'],s['warmup_runs'],s['captured_logits'],s['runner_checked_logits']),(2,2,8,16))
    def test_reject_schedule(self):
        c,r,cap=self.fixture();r['cpp_rows'][0]['backend']=1
        with self.assertRaises(ValueError):self.audit(c,r,cap)
    def test_reject_digest(self):
        c,r,cap=self.fixture();r['cpp_rows'][0]['output_fnv64']+=1
        with self.assertRaises(ValueError):self.audit(c,r,cap)
    def test_reject_summary(self):
        c,r,cap=self.fixture();r['summary']={}
        with self.assertRaises(ValueError):self.audit(c,r,cap)
    def test_excludes_warmup(self):
        c,r,cap=self.fixture();r['cpp_rows'][0]['prefill_ns']=999999999
        self.assertAlmostEqual(self.audit(c,r,cap)['groups'][0]['prefill_ms']['median'],.0001)
if __name__=='__main__':unittest.main()
