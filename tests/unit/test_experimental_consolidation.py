import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import consolidate_experiments as c


class ConsolidationTests(unittest.TestCase):
    def test_visible_pairs(self):
        self.assertEqual(c.visible_pairs(2048,0),2048*2049//2)
        self.assertEqual(c.visible_pairs(2048,128),2048*128-128*127//2)
        self.assertEqual(c.visible_pairs(8,128),36)

    def test_roofline_units(self):
        r=c.point('test','linear','x',2_000_000,1_000_000,2,'unit','ideal')
        self.assertEqual(r['arithmetic_intensity'],2)
        self.assertEqual(r['achieved_useful_gflops'],1)
        self.assertEqual(r['modeled_effective_gbs'],.5)
        self.assertEqual(r['modeled_roof_gflops'],640)
        self.assertEqual(r['ideal_regime'],'memory-side')
        self.assertEqual(c.PEAK/c.BW,25.3125)

    def test_crossovers_observed(self):
        self.assertEqual(c.crossovers([(1,3),(8,2),(32,.5)]),[dict(lower=8,upper=32,ratio_lower=2,ratio_upper=.5)])
        self.assertEqual(c.crossovers([(1,2),(8,3)]),[])

    def test_distribution(self):
        r=c.checked_dist(list(range(1,11)),5.5)
        self.assertAlmostEqual(r['p05'],1.45)
        self.assertAlmostEqual(r['p95'],9.55)
        with self.assertRaises(ValueError):c.checked_dist(list(range(1,11)),9)
        with self.assertRaises(ValueError):c.distribution([1,2])

    def test_canonical_digest(self):
        self.assertEqual(c.digest(c.canonical({'a':1,'b':2})),c.digest(c.canonical({'b':2,'a':1})))
        self.assertNotEqual(c.digest(c.canonical({'a':1})),c.digest(c.canonical({'a':2})))
