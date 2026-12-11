import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

from test_football_cleaning import c, fixture, record, ROOT
import split_football as s


def docs(n=71):
    rows=[]
    for i in range(1,n+1):
        r=record(i,title=f'Fútbol {i}',text='Fútbol '+ ' '.join(f'w{i}x{j}' for j in range(170+i)))
        r['theme']=f'theme{i%4}'
        rows.append(r)
    return rows


class TestSplit(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(s.counts(71),(64,4,3))
        self.assertEqual(s.counts(3),(1,1,1))
        for n in range(3,100):
            self.assertEqual(sum(s.counts(n)),n)
            self.assertGreater(min(s.counts(n)),0)
    def test_determinism_and_coverage(self):
        rows=docs(); a,t=s.partition(rows,1337,128); b,u=s.partition(rows[::-1],1337,128)
        self.assertEqual((a,t),(b,u))
        self.assertEqual([len(a[n]) for n in s.NAMES],[64,4,3])
        self.assertEqual({r['page_id'] for part in a.values() for r in part},set(range(1,72)))
        self.assertEqual({r['theme'] for r in a['train']},{r['theme'] for r in rows})
    def test_byte_optimization(self):
        rows=docs(); a,_=s.partition(rows,1337,1); b,_=s.partition(rows,1337,128)
        def score(parts):
            total=sum(r['text_bytes'] for r in rows)
            return sum(abs(100*sum(r['text_bytes'] for r in parts[n])-ratio*total) for n,ratio in zip(s.NAMES,s.RATIOS))
        self.assertLessEqual(score(b),score(a))
    def test_unique_theme_kept_train(self):
        rows=docs(); rows[0]['theme']='singleton'
        parts,_=s.partition(rows,1337,128)
        self.assertIn(1,[r['page_id'] for r in parts['train']])
    def test_duplicate_id(self):
        rows=docs(3); parts=dict(train=[rows[0]],val=[rows[0]],test=[rows[2]])
        with self.assertRaisesRegex(ValueError,'Duplicate'): s.check_leakage(parts,c.load(ROOT/'configs/football_cleaning_reviewed.json'))
    def test_near_duplicate_cross_split(self):
        a,b,d=docs(3); b['text']=a['text']+' otra'; b['sha256']=c.text_hash(b['text']); b['text_bytes']=len(b['text'].encode())
        with self.assertRaisesRegex(ValueError,'Near duplicate'): s.check_leakage(dict(train=[a],val=[b],test=[d]),c.load(ROOT/'configs/football_cleaning_reviewed.json'))
    def test_offsets_utf8(self):
        a,b,d,e=docs(4); parts=dict(train=[a,b],val=[d],test=[e]); out,stats=s.export_parts(parts)
        for line in out['train.offsets.tsv'].decode().splitlines()[1:]:
            pid,rev,start,length,h=line.split('\t'); start,length=int(start),int(length)
            self.assertEqual(c.digest(out['train.txt'][start:start+length]),h)
        self.assertEqual(stats['train']['file_bytes'],stats['train']['text_bytes']+2)
    def test_end_to_end_replay_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/'raw'; clean=root/'clean'; out=root/'out'; cfg=ROOT/'configs/football_cleaning_reviewed.json'
            fixture(raw,docs(20))
            with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                self.assertEqual(c.run(argparse.Namespace(raw=raw,out=clean,config=cfg,workers=1,target_bytes=1)),0)
                args=argparse.Namespace(raw=raw,clean=clean,out=out,config=cfg,minimum_bytes=1,seed=1337,trials=128,verify_only=False)
                self.assertEqual(s.run(args),0)
                args.verify_only=True; self.assertEqual(s.run(args),0)
                (out/'train.txt').write_bytes(b'bad')
                with self.assertRaisesRegex(ValueError,'Output mismatch'): s.run(args)
                (clean/'articles.jsonl').write_bytes(b'bad')
                with self.assertRaisesRegex(ValueError,'Clean file hash mismatch'): s.run(args)

if __name__=='__main__': unittest.main()
