import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_cuda_attention import GPU_STAGES,STAGES,FIXTURE,FIXTURE_SHA256,sha,compare
class CudaAttentionVerifierTests(unittest.TestCase):
    def test_all_stages(self):
        self.assertEqual(GPU_STAGES,STAGES)
        self.assertIn('attention',GPU_STAGES)
        self.assertEqual(len(GPU_STAGES),16)
    def test_frozen_counts(self):
        raw=FIXTURE.read_bytes().replace(b'\r\n',b'\n')
        self.assertEqual(sha(raw),FIXTURE_SHA256)
        f=json.loads(raw)
        self.assertEqual(len(f['cases']),6)
        self.assertEqual(sum(len(c['stages'][s]['values']) for c in f['cases'] for s in GPU_STAGES),100928)
    def test_attention_corruption(self):
        expected={'shape':[1,2],'values':[1.,2.]}
        for bad in ({'shape':[1,2],'values':[1.,3.]},{'shape':[2,1],'values':[1.,2.]},{'shape':[1,2],'values':[float('inf'),2.]}):
            with self.assertRaises(ValueError):compare(bad,expected,1e-3,1e-4)
