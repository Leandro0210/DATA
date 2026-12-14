import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from verify_inference_server import audit_probe

class ServerReferenceTests(unittest.TestCase):
    def setUp(self):
        self.base=[dict(prompt_ids=[i],generated_ids=[i+1],continuation_hex='61',position=1,stop_reason='max_new_tokens') for i in range(4)]
        self.probe=dict(backend='cpu-seq',clients=1,failed_id=3,metrics=dict(accepted=4,succeeded=3,failed=1,rejected=0,peak_outstanding=1,queued=0,active=0,accepting=False),rows=[dict(client=c,round=r,case=k,id=i,queue_ns=0,service_ns=1,**self.base[k]) for c,r,k,i in [(0,0,0,1),(0,1,1,2),(1,0,0,4)]])
    def test_valid(self):self.assertEqual(audit_probe(self.probe,self.base,'cpu-seq',1),3)
    def test_wrong_response(self):
        self.probe['rows'][0]['generated_ids']=[999]
        with self.assertRaises(ValueError):audit_probe(self.probe,self.base,'cpu-seq',1)
    def test_duplicate_id(self):
        self.probe['rows'][1]['id']=1
        with self.assertRaises(ValueError):audit_probe(self.probe,self.base,'cpu-seq',1)
    def test_metrics(self):
        self.probe['metrics']['active']=1
        with self.assertRaises(ValueError):audit_probe(self.probe,self.base,'cpu-seq',1)
