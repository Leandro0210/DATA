import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('acquire_football', ROOT/'scripts/acquire_football.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class TestAcquisition(unittest.TestCase):
    def test_html_and_metadata(self):
        r = a.make_record({'page_id':7,'title':'X','theme':'bolivia','discovery':'seed'}, {
            'title':'Fútbol','pageid':7,'revid':10,'text':'<div><table><tr><td><p>omitir</p></td></tr></table><p>Fútbol &amp; gol<sup>[1]</sup><br>Bolivia.</p><ul><li><p>no</p></li></ul></div>',
            'categories':[{'category':'Fútbol'}]})
        self.assertEqual(r['text'], 'Fútbol & gol Bolivia.')
        self.assertEqual(r['sha256'], a.sha(r['text']))
        self.assertEqual(r['text_bytes'], len(r['text'].encode('utf-8')))
        self.assertEqual(r['revision_url'], 'https://es.wikipedia.org/?oldid=10')
        self.assertEqual(r['categories'], ['Fútbol'])
        self.assertEqual(r['html_sha256'], a.sha(r['html']))

    def test_invalid_revision(self):
        with self.assertRaises(ValueError):
            a.make_record({'page_id':7}, {'title':'X','pageid':8,'revid':10,'text':'<p>x</p>'})

    def test_continuation(self):
        class Mock:
            def get(self, **kw):
                if 'sroffset' not in kw:
                    return {'query':{'search':[1]},'continue':{'continue':'-||','sroffset':1}}
                return {'query':{'search':[2,3]}}
        self.assertEqual(a.collect(Mock(),'search',{},2),[1,2])

    def test_maxlag_retry(self):
        responses = iter([{'error':{'code':'maxlag','lag':10}}, {'query':{'ok':True}}])
        sleeps = []
        c = a.Client(opener=lambda *args,**kw:io.BytesIO(json.dumps(next(responses)).encode()), sleep=sleeps.append)
        self.assertEqual(c.get(action='query'), {'query':{'ok':True}})
        self.assertEqual(c.requests, 2)
        self.assertIn(10, sleeps)

    def test_http_429_retry_after(self):
        from email.message import Message
        headers = Message(); headers['Retry-After']='30'
        calls = []
        def opener(*args, **kwargs):
            calls.append(1)
            if len(calls)==1:
                raise HTTPError('https://example.invalid',429,'rate limit',headers,None)
            return io.BytesIO(b'{"ok":true}')
        sleeps=[]
        c=a.Client(opener=opener,sleep=sleeps.append)
        self.assertEqual(c.get(action='query'),{'ok':True})
        self.assertIn(30,sleeps)

    def test_permanent_api_error(self):
        c=a.Client(opener=lambda *args,**kw:io.BytesIO(b'{"error":{"code":"badvalue"}}'), sleep=lambda x:None)
        with self.assertRaises(a.ApiError): c.get(action='query')
        self.assertEqual(c.requests,1)

    def test_export_dedup_and_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            candidates=[{'page_id':i,'theme':'clubes','discovery':'seed','title':str(i)} for i in (1,2,3)]
            a.dump(root/'candidates.json',{'candidates':candidates})
            for c,t in zip(candidates, ['Fútbol español','Fútbol español','x']):
                r=a.make_record(c,{'pageid':c['page_id'],'revid':10+c['page_id'],'title':c['title'],'text':f'<p>{t}</p>'})
                a.dump(root/'pages'/f"{c['page_id']}.json",r)
            m=a.export(root,candidates,5,5,0)
            self.assertEqual(m['accepted_documents'],1)
            self.assertEqual(m['excluded_exact_duplicates'],1)
            self.assertEqual(m['excluded_short'],1)
            self.assertTrue(m['target_reached'])
            self.assertEqual(len((root/'articles.jsonl').read_text(encoding='utf-8').splitlines()),1)
            path=root/'pages/1.json'; r=a.load(path); r['text']='corrupted'; a.dump(path,r)
            with self.assertRaises(ValueError): a.export(root,candidates,5,5,0)

    def test_resume(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); config=root/'config.json'; a.dump(config,{'themes':[]})
            args=SimpleNamespace(out=root/'raw',config=config,delay=1.5,target_bytes=1000,min_article_bytes=1,max_new_pages=1)
            candidates=[{'page_id':i,'title':str(i),'theme':'clubes','discovery':'seed'} for i in (1,2)]
            calls=[]
            class Fake:
                requests=0
                def __init__(self,*args): pass
                def get(self,**kw):
                    self.requests+=1; i=kw['pageid']; calls.append(i)
                    return {'parse':{'pageid':i,'title':str(i),'revid':i,'text':f'<p>Fútbol {i}</p>'}}
            with patch.object(a,'Client',Fake), patch.object(a,'discover',return_value=candidates) as d:
                self.assertEqual(a.run(args),2)
                self.assertEqual(a.run(args),2)
                self.assertEqual(d.call_count,1)
            self.assertEqual(calls,[1,2])

    def test_round_robin(self):
        class Fake:
            def get(self,**kw):
                if 'titles' in kw:
                    return {'query':{'pages':[{'pageid':int(kw['titles']),'ns':0,'title':kw['titles']}]}}
                return {'query':{'search':[{'pageid':3,'ns':0,'title':'3'}]}}
        cfg={'themes':[{'name':str(i),'seeds':[str(i)],'query':'fútbol','categories':[]} for i in (1,2)]}
        self.assertEqual([r['page_id'] for r in a.discover(Fake(),cfg)],[1,2,3])

if __name__=='__main__': unittest.main()
