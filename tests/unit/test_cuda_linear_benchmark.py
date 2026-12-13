import struct
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from benchmark_cuda_linear import audit, algorithms, digest, FIELDS, parse_csv

class LinearBenchmarkTests(unittest.TestCase):
    def sample(self):
        raw=struct.pack('<2f',1,2);capture=raw*3;rows=[];algs=algorithms(1)
        for r in range(3):
            for k in range(3):
                a=algs[(k+r)%3]
                rows.append(dict(zip(FIELDS,('test',1,3,2,a,r,int(r<1),10000 if r==0 else (100 if a=='naive' else 50),2,0.,0.,digest(raw)))))
        return rows,capture
    def check(self,rows,raw):return audit(rows,raw,ops=(('test',3,2),),lengths=(1,),runs=2,warm=1)
    def test_warmup_excluded(self):
        rows,raw=self.sample();r=self.check(rows,raw);self.assertEqual((r['measured'],r['warmup'],r['values_checked'],r['captured_values']),(6,3,18,6));self.assertEqual(r['summary'][1]['speedup_vs_naive'],2)
    def test_schedule(self):
        rows,raw=self.sample();rows[0]['algorithm']='warp256'
        with self.assertRaises(ValueError):self.check(rows,raw)
    def test_digest(self):
        rows,raw=self.sample();rows[-1]['output_fnv64']+=1
        with self.assertRaises(ValueError):self.check(rows,raw)
    def test_capture(self):
        rows,raw=self.sample()
        with self.assertRaises(ValueError):self.check(rows,raw[:-1])
        with self.assertRaises(ValueError):self.check(rows,raw[:8]+struct.pack('<2f',1,9)+raw[16:])
    def test_metric(self):
        rows,raw=self.sample();rows[0]['max_abs']=.01
        with self.assertRaises(ValueError):self.check(rows,raw)
    def test_csv(self):
        rows,_=self.sample();s=','.join(FIELDS)+'\n'+','.join(str(rows[0][k]) for k in FIELDS)+'\n';self.assertEqual(parse_csv(s),rows[:1])
        with self.assertRaises(ValueError):parse_csv('bad\n1\n')
