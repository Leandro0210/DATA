import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_sampling import probabilities,select,uniforms

class SamplingReferenceTests(unittest.TestCase):
    def test_greedy_tie(self):
        self.assertEqual(probabilities([2,2,1],0,0,1),[(0,1.)])
    def test_nucleus_after_topk(self):
        self.assertEqual(probabilities([3,3,0],1,2,.5),[(0,1.)])
        self.assertEqual(probabilities([3,3,0],1,2,.51),[(0,.5),(1,.5)])
    def test_temperature(self):
        self.assertAlmostEqual(probabilities([1,0],2,0,1)[0][1],1/(1+math.exp(-.5)))
    def test_rng_and_boundary(self):
        self.assertEqual(next(uniforms(0,1)),(0xe220a8397b1dcdaf>>11)/2**53)
        self.assertEqual(select([(0,.5),(1,.5)],.5),1)
