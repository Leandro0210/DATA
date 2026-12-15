import unittest,sys,json,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from package_f10_final_colab import prior,all_pins,NEW,DOC,DOC_SHA,PIN,sha,canon,EVIDENCE,EVIDENCE_SHA
class FinalCoverage(unittest.TestCase):
    def test_previous_330(self):
        p=prior(ROOT);self.assertEqual(len(p),330);self.assertFalse(set(p)&NEW);self.assertNotEqual(p[DOC],DOC_SHA)
    def test_heldout_pins(self):
        p=all_pins(ROOT);self.assertEqual(p[DOC],DOC_SHA);self.assertEqual(p[EVIDENCE],EVIDENCE_SHA)
        for n,h in p.items():
            if n.endswith(('val.txt','test.txt','val.offsets.tsv','test.offsets.tsv')):self.assertEqual(sha((ROOT/n).read_bytes()),h)
    def test_profile_evidence(self):
        p=ROOT/EVIDENCE;self.assertEqual(sha(p.read_bytes()),EVIDENCE_SHA)
        with zipfile.ZipFile(p) as z:
            m=json.loads(z.read('evidence_manifest.json'));self.assertEqual(len(m),38);self.assertEqual(set(z.namelist()),set(m)|{'evidence_manifest.json'});self.assertTrue(all(sha(z.read(n))==h for n,h in m.items()))
    def test_experiment_sources(self):
        for n in NEW:
            self.assertTrue((ROOT/n).is_file(),n)
if __name__=='__main__':unittest.main()
