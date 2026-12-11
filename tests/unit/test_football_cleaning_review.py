import unittest
from test_football_cleaning import c, ROOT, record
import benchmark_football_cleaning as b

class TestReview(unittest.TestCase):
    def test_reviewed_policy(self):
        p=c.load(ROOT/'configs/football_cleaning_reviewed.json'); c.validate_policy(p)
        for title in ['Club Blooming','Roy Keane','Estadio Presidente Perón']:
            self.assertEqual(c.classify(record(title=title,text='Texto de prueba sin señal.'),p)[0],'keep')
        for title in ['Bill Walsh','Estadio']:
            self.assertEqual(c.classify(record(title=title),p)[0],'review')
        self.assertEqual(c.classify(record(title='Knute Rockne'),p)[0],'exclude')
        self.assertEqual(c.classify(record(title='Fútbol americano'),p)[0],'exclude')
    def test_reviewed_still_rejects_short(self):
        p=c.load(ROOT/'configs/football_cleaning_reviewed.json')
        _,a=c.prepare(record(title='Club Blooming',text='Breve.'),p)
        self.assertEqual(a['reason'],'too_short_after_cleaning')
    def test_benchmark_equivalence(self):
        p=c.load(ROOT/'configs/football_cleaning_reviewed.json'); p['min_article_bytes']=1
        result=b.benchmark([record()],p,[1,2],2,1)
        self.assertEqual(len(result['samples'][1]),2)
        self.assertEqual(len(result['samples'][2]),2)
        self.assertEqual(result['statistics']['1']['prepare_seconds']['speedup'],1)
        self.assertEqual(result['statistics']['1']['processing_seconds']['efficiency_percent'],100)

if __name__=='__main__': unittest.main()
