import sys,unittest,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import benchmark_sampled as v
class SampledTests(unittest.TestCase):
    def test_schedule(self):
        p=v.plan('formal');self.assertEqual([c['id'] for c in p],['S1-C32','S1-C256','S2-B1','S2-B16','S5-B1','S5-B64']);self.assertEqual(sum(len(c['labels']) for c in p),22)
    def test_uniforms(self):
        c=v.plan('smoke')[1];k=v.control(c);self.assertEqual(len(k['prompts'][0]),29);self.assertEqual(len(k['rounds'][0]['initial']),4);self.assertEqual(k['rounds'][1]['initial'],[]);self.assertEqual(v.control(c),k)
    def test_sample(self):
        c=v.plan('smoke')[2];k=v.control(c);blob=b'';rows=[]
        for i,r in enumerate(k['rounds']):
            x=r['logits'][0];blob+=struct.pack('<1024f',*x);rows.append(dict(round=i,warmup=int(i<c['warmup']),context=0,elapsed_ns=100,cache_bytes=0,input_ids=[],sampled_ids=[v.select(v.probabilities(x,1.,0,.9),r['uniform'][0])]))
        self.assertEqual(v.verify_case(c,k,rows,blob)['decisions'],3);rows[0]['sampled_ids'][0]=-1
        with self.assertRaises(ValueError):v.verify_case(c,k,rows,blob)
    def test_bad_capture(self):
        c=v.plan('smoke')[2]
        with self.assertRaises(ValueError):v.verify_case(c,v.control(c),[],b'')
    def test_exact_context(self):
        c=v.plan('smoke')[0];k=v.control(c);self.assertEqual(len(k['prompts'][0]),31);self.assertTrue(all(len(r['initial'])==1 for r in k['rounds']))
if __name__=='__main__':unittest.main()
