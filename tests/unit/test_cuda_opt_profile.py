import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from audit_cuda_opt_profile import audit

class ProfileTests(unittest.TestCase):
    def fixture(self,p):
        with closing(sqlite3.connect(p)) as db, db:
            db.executescript('''CREATE TABLE StringIds(id INTEGER,value TEXT);
            INSERT INTO StringIds VALUES(1,'cudaMalloc_v3020'),(2,'cudaDeviceSynchronize_v3020'),(3,'decode');
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
            INSERT INTO NVTX_EVENTS VALUES(100,200,1,'prefill',NULL),(300,400,1,NULL,3);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(nameId INTEGER,start INTEGER,end INTEGER,globalTid INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,110,115,1),(2,180,190,1),(2,380,390,1),(1,310,315,2),(1,10,15,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(120,150),(320,350);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,bytes INTEGER,copyKind INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(140,160,4096,2),(360,370,4096,2);''')
    def audit_and_check_closed(self,p):
        # Keep a strong reference so the test cannot pass merely because of GC.
        connect=sqlite3.connect
        opened=[]
        def tracked_connect(*args,**kwargs):
            db=connect(*args,**kwargs)
            opened.append(db)
            return db
        try:
            with patch('audit_cuda_opt_profile.sqlite3.connect',side_effect=tracked_connect):
                return audit(p)
        finally:
            try:
                self.assertEqual(len(opened),1)
                for db in opened:
                    with self.assertRaises(sqlite3.ProgrammingError):
                        db.execute('SELECT 1')
            finally:
                for db in opened:
                    db.close()
    def test_ranges_and_union(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.sqlite';self.fixture(p);r=self.audit_and_check_closed(p)
            self.assertEqual(r['prefill']['malloc_calls'],1);self.assertEqual(r['decode']['malloc_calls'],0)
            self.assertEqual(r['prefill']['gpu_kernel_copy_union_ns'],40);self.assertEqual(r['decode']['uncovered_ns'],60)
            self.assertEqual(r['decode']['copies_by_cupti_kind']['2']['bytes'],4096)
    def test_missing_phase(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.sqlite';self.fixture(p)
            with closing(sqlite3.connect(p)) as db, db:db.execute('DELETE FROM NVTX_EVENTS WHERE textId=3')
            with self.assertRaises(ValueError):self.audit_and_check_closed(p)
    def test_duplicate_phase(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.sqlite';self.fixture(p)
            with closing(sqlite3.connect(p)) as db, db:db.execute('INSERT INTO NVTX_EVENTS VALUES(500,600,1,"prefill",NULL)')
            with self.assertRaises(ValueError):self.audit_and_check_closed(p)
