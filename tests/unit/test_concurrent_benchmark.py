import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import benchmark_concurrent as b

class ConcurrentBenchmarkTests(unittest.TestCase):
    def fixture(self):
        base=[dict(prompt_ids=[1],generated_ids=[0]*n,continuation_hex='00'*n,position=n,stop_reason='max_new_tokens') for n in (12,6,4)]
        rounds=[]
        for k in range(2):
            rows=[]
            for j in range(6):
                ref=base[j%3];n=len(ref['generated_ids']);rows.append(dict(ref,client=0,request=j,case=j%3,id=k*6+j+1,slot=0,client_ns=100,queue_ns=10,service_ns=80,ttft_ns=20,itl_ns=[1]*(n-1),decode_batch_sizes=[1]*(n-1)))
            rounds.append(dict(round=k,warmup=k==0,elapsed_ns=1000 if k else 2000,metrics=dict(accepted=6,succeeded=6,failed=0,rejected=0,active=0,queued=0,peak_active_cumulative=1,peak_outstanding_cumulative=1,cache_bytes=3164160,generated_tokens=44,refills=0,slot_reuses=5 if k==0 else 6,decode_histogram=[0,38]),rows=rows))
        return dict(backend='cpu-seq',policy='fifo',clients=1,slots=1,warmups=1,runs=1,requests_per_client=6,closed=True,rounds=rounds),base
    def test_summary(self):
        x,basis=self.fixture();s=b.audit_server(x,basis,'cpu-seq',1,'fifo',1,1)
        self.assertEqual(s['median_tokens_s'],44e6);self.assertEqual(s['mean_decode_batch'],1);self.assertEqual(s['latency']['p99_ms'],.0001);self.assertEqual(s['measured_requests'],6)
    def test_reject_corruption(self):
        x,basis=self.fixture()
        for key,val in [('id',1),('generated_ids',[3]),('ttft_ns',999),('decode_batch_sizes',[2]*11)]:
            bad=copy.deepcopy(x);bad['rounds'][1]['rows'][0][key]=val
            with self.assertRaises(ValueError):b.audit_server(bad,basis,'cpu-seq',1,'fifo',1,1)
    def test_histogram(self):
        x,basis=self.fixture();x['rounds'][1]['metrics']['decode_histogram']=[0,37]
        with self.assertRaises(ValueError):b.audit_server(x,basis,'cpu-seq',1,'fifo',1,1)
    def test_counter(self):
        x=dict(clients=1,updates_per_client=b.UPDATES,warmups=1,runs=1,rows=[dict(round=k,warmup=k==0,mode=('mutex','atomic')[(k+j)%2],count=b.UPDATES,elapsed_ns=100 if (k+j)%2 else 200) for k in range(2) for j in range(2)])
        self.assertEqual(b.audit_counters(x,1,1,1)['speedup'],2)
        x['rows'][2]['count']-=1
        with self.assertRaises(ValueError):b.audit_counters(x,1,1,1)
    def test_percentile(self):self.assertAlmostEqual(b.percentile([1,3,5],.95),4.8)
