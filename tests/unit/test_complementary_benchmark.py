import sys,unittest,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import benchmark_complementary as b

class ComplementaryTests(unittest.TestCase):
    def test_schedule(self):
        p=b.attention_plan('formal');self.assertEqual(len(p),36);self.assertEqual(sum(x[-1] for x in p),360);self.assertEqual(sum(x[0]*x[1] for x in p),11010048)
    def test_smoke_schedule(self):
        self.assertEqual(len(b.attention_plan('smoke')),8);self.assertEqual(len(b.attention_plan('smoke',True)),12)
    def test_bpe_schedule(self):
        order=b.bpe_order();self.assertEqual(len(order),12);self.assertTrue(all(set(row)==set(b.BPE_LABELS) and len(row)==5 for row in order));self.assertEqual(order,b.bpe_order())
    def test_matches(self):
        self.assertTrue(b.matches(b'a\r\n',b.sha(b'a\n')));self.assertFalse(b.matches(b'a\r\n',b.sha(b'a\n'),False));self.assertFalse(b.matches(b'wrong',b.sha(b'right')))
    def test_capture(self):
        # Keep the regression suite stdlib-only; formal capture auditor requires NumPy.
        try:import numpy
        except ImportError:self.skipTest('NumPy not installed')
        r=struct.pack('<2f',1,-2);self.assertEqual(b.capture_error(r,r),(0.,0.));
        with self.assertRaises((RuntimeError,ValueError)):b.capture_error(struct.pack('<2f',1,3),r)
        with self.assertRaises((RuntimeError,ValueError)):b.capture_error(struct.pack('<2f',float('nan'),0),r)
if __name__=='__main__':unittest.main()
