import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_continuous import schedule, audit_diagnostic, audit_probe
class ContinuousTests(unittest.TestCase):
    def test_schedule(self):
        s=schedule(32);self.assertEqual(len(s),51);self.assertEqual([x for x in s if x[0]=='decode' and x[3]==16][-1],('decode',0,2,16));self.assertEqual(s[-2:], [('reuse',15,3,2),('reuse',1,4,2)])
    def test_diagnostic_rejects_shape(self):
        with self.assertRaises((ValueError,RuntimeError)):audit_diagnostic(dict(backend='cpu-seq',cache_bytes=274432,invalid=7,rows=[]),'cpu-seq','tiny_random')
    def test_probe_rejects_identity(self):
        with self.assertRaises((ValueError,RuntimeError)):audit_probe(dict(backend='other',clients=1,slots=4,policy='continuous'),[],'cpu-seq',1,4,'continuous')
    def test_diagnostic_schedule_positions(self):
        s=schedule(256);self.assertEqual(s[47],('prefill',15,256,1));self.assertEqual(s[48],('prefill',15,2,1))
