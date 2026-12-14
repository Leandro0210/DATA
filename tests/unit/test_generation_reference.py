import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_generation import encode,decode,expansions,audit
class GenerationReferenceTests(unittest.TestCase):
    def test_rank_and_nonoverlap(self):
        m=[(97,97,256),(256,97,257)]
        self.assertEqual(encode(b'aaaaa',m),[256,257]);self.assertEqual(decode([256,257],expansions(m)),b'aaaaa')
    def test_raw_bytes(self):
        raw=b'\x00\xff\xc3\xba';self.assertEqual(decode(encode(raw,[]),expansions([])),raw)
    def test_reject_token(self):
        with self.assertRaises(ValueError):decode([-1],expansions([]))
