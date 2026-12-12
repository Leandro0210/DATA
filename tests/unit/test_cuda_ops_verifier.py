import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_cuda_ops import GPU_STAGES, STAGES, compare, FIXTURE, FIXTURE_SHA256, sha
import json

class CudaOpsVerifierTests(unittest.TestCase):
    def test_attention_excluded(self):
        self.assertEqual(set(STAGES)-set(GPU_STAGES),{'attention'})
        self.assertEqual(len(GPU_STAGES),15)
    def test_frozen_expected_count(self):
        raw=FIXTURE.read_bytes().replace(b'\r\n',b'\n')
        self.assertEqual(sha(raw),FIXTURE_SHA256)
        f=json.loads(raw)
        self.assertEqual(sum(len(c['stages'][s]['values']) for c in f['cases'] for s in GPU_STAGES),97920)
    def test_comparison_rejects_errors(self):
        good={'shape':[1,2],'values':[0.,1.]}
        for bad in ({'shape':[2,1],'values':[0.,1.]},{'shape':[1,2],'values':[0.,2.]},{'shape':[1,2],'values':[0.,float('nan')]}):
            with self.assertRaises(ValueError):compare(bad,good,1e-3,1e-4)
    def test_comparison_accepts_tolerance(self):
        stats=compare({'shape':[1,2],'values':[0.0001,1.00001]},{'shape':[1,2],'values':[0.,1.]},1e-3,1e-4)
        self.assertEqual(stats['values'],2);self.assertLess(stats['max_tolerance_fraction'],1.)
