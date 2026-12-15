import sys, tempfile, unittest, sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from audit_f10_profile import union,audit_trace,PHASES
from package_f10_profile_colab import sha,read_exact,safe

class ProfileTests(unittest.TestCase):
    def test_union(self):
        self.assertEqual(union([(1,5),(2,3),(4,10),(12,14)]),11)
        self.assertEqual(union([]),0)
        with self.assertRaises(ValueError):union([(4,1)])
    def test_safe(self):
        for p in ('../a','/a','a/../x','a\\b','C:x','a//x'):
            self.assertFalse(safe(p))
        self.assertTrue(safe('src/x.cpp'))
    def test_pin_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'src').mkdir();(root/'src/a.cpp').write_bytes(b'a\r\nb\r\n')
            self.assertEqual(read_exact(root,'src/a.cpp',sha(b'a\nb\n')),(b'a\nb\n',True))
            (root/'models').mkdir();(root/'models/x').write_bytes(b'a\r\n')
            with self.assertRaises(ValueError):read_exact(root,'models/x',sha(b'a\n'))
    def test_trace_fixture(self):
        # Synthetic SQLite exercises analysis only, never reported as measured data.
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'synthetic.sqlite';db=sqlite3.connect(p)
            db.executescript('CREATE TABLE NVTX_EVENTS(start,end,globalTid,text);CREATE TABLE StringIds(id,value);CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId);CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end);CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,bytes,copyKind);')
            db.execute("INSERT INTO StringIds VALUES (1,'cudaDeviceSynchronize')")
            names=['tokenize','prefill','sample']+['decode','sample']*8
            for i,name in enumerate(names):
                a=i*100;db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)',(a,a+90,42,name))
                if name in ('prefill','decode'):
                    db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?)',(a+10,a+30));db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?)',(a+20,a+40,16,2));db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)',(a+41,a+45,42,1))
            db.commit();db.close();r=audit_trace(p,'data');self.assertEqual(r['decode']['ranges'],8);self.assertEqual(r['decode']['gpu_kernel_copy_union_ns'],240);self.assertEqual(r['decode']['kernel_copy_overlap_ns'],80);self.assertEqual(r['decode']['uncovered_ns'],480);self.assertEqual(r['decode']['sync_calls'],8)
            with self.assertRaises(ValueError):audit_trace(p,'torch')
            db=sqlite3.connect(p);db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (95,105)');db.commit();db.close()
            with self.assertRaises(ValueError):audit_trace(p,'data')
if __name__=='__main__':unittest.main()
