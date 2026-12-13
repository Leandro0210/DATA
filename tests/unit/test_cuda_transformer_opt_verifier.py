import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_cuda_transformer_opt import metrics
class CudaTransformerOptVerifierTests(unittest.TestCase):
    def test_tolerance(self):
        ref={'shape':[1,2],'values':[0.,1.]};y={'shape':[1,2],'values':[.0001,1.0001]}
        self.assertEqual(metrics(y,ref,ref,ref)['argmax'],1)
    def test_argmax_rejected(self):
        ref={'shape':[1,2],'values':[1.,1.0001]};y={'shape':[1,2],'values':[1.0001,1.]}
        with self.assertRaises(Exception):metrics(y,ref,ref,ref)
    def test_error_rejected(self):
        ref={'shape':[1,2],'values':[0.,1.]};y={'shape':[1,2],'values':[0.,1.1]}
        with self.assertRaises(Exception):metrics(y,ref,ref,ref)
    def test_naive_rejected(self):
        ref={'shape':[1,2],'values':[0.,1.]};bad={'shape':[1,2],'values':[0.,1.1]}
        with self.assertRaises(Exception):metrics(ref,ref,ref,bad)
