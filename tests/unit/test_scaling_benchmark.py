import sys,tempfile,unittest,struct,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import benchmark_scaling as s
class ScalingTests(unittest.TestCase):
    def test_schedule(self):
        p=s.plan('formal');self.assertEqual(len(p),13);self.assertEqual(len({c['id'] for c in p}),13);self.assertEqual(sum(c['batch']==16 for c in p),2);self.assertTrue(all(c['prompt']+ (12 if c['phase']=='decode' else 0)<=c['config']['context'] for c in p))
    def test_weights(self):
        cfg=s.config(32,2,32,8)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'w.bin';pin=s.weights(cfg,p);self.assertEqual(pin,s.weights(cfg));self.assertEqual(pin['sha256'],hashlib.sha256(p.read_bytes()).hexdigest());self.assertEqual(p.read_bytes()[:36],s.header(cfg));self.assertEqual(pin['parameters'],59712)
    def test_cache(self):self.assertEqual(s.cache_bytes(s.config(1024,12,2048,0),16),3223584768)
    def test_tokens(self):
        c=s.plan('smoke')[2];t=s.tokens(c);self.assertEqual(len(t),4);self.assertEqual(len(t[0]),32);self.assertNotEqual(t[0],t[1]);self.assertEqual(t,s.tokens(c))
    def test_counts(self):self.assertEqual(len(s.plan('smoke')),6);self.assertEqual(sum(len(c['labels']) for c in s.plan('smoke')),10)
