import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import clean_football as c

POLICY = c.load(ROOT/'configs/football_cleaning.json')


def record(pid=1, title='Fútbol', text='El fútbol asociación es un deporte.', categories=None):
    return dict(page_id=pid,revision_id=pid+100,title=title,theme='fundamentos',language='es',text=text,
                text_bytes=len(text.encode('utf-8')),sha256=c.text_hash(text),categories=categories or [],
                revision_url='https://es.wikipedia.org/?oldid='+str(pid+100),history_url='https://es.wikipedia.org/',
                license='CC BY-SA 4.0',license_url='https://creativecommons.org/licenses/by-sa/4.0/',
                attribution='Wikipedia',url='https://es.wikipedia.org/?curid='+str(pid))


def policy(**kwargs):
    return dict(POLICY,min_article_bytes=1,**kwargs)


def fixture(root, records):
    root.mkdir()
    for name in c.RAW_FILES:
        (root/name).write_bytes(c.jsonl(records) if name=='articles.jsonl' else b'fixture\n')
    m=dict(files={n:c.digest((root/n).read_bytes()) for n in c.RAW_FILES},accepted_documents=len(records),
           text_bytes=sum(r['text_bytes'] for r in records),revisions=[{k:r[k] for k in ('page_id','revision_id','sha256')} for r in records])
    (root/'manifest.json').write_bytes(c.encoded_json(m))
    return m


class TestCleaning(unittest.TestCase):
    def test_unicode(self):
        self.assertEqual(c.normalize('Fu\u0301tbol\u200b ,  ¡ hola ! [12]\r\n\r\nAño 2026.'),'Fútbol, ¡hola!\n\nAño 2026.')
    def test_idempotence(self):
        t=c.normalize('A   B\n C [1]'); self.assertEqual(c.normalize(t),t)
    def test_title_exclusion(self):
        for title in ('Fútbol americano','Fútbol de reglas internacionales','Selección de fútbol playa de Brasil','Liga de fútbol sala','Fútbol australiano','Knute Rockne'):
            self.assertEqual(c.classify(record(title=title),POLICY)[0],'exclude',title)
    def test_history_mentions_other_codes(self):
        self.assertEqual(c.classify(record(title='Historia del fútbol',text='El fútbol asociación y el fútbol americano tienen historias distintas.'),POLICY)[0],'keep')
    def test_review(self):
        self.assertEqual(c.classify(record(title='Bill Walsh'),POLICY)[0],'review')
        self.assertEqual(c.classify(record(title='Persona',text='Entrenador de fútbol americano.'),POLICY)[0],'review')
        self.assertEqual(c.classify(record(title='Persona',text='Biografía sin contexto.'),POLICY)[0],'review')
    def test_positive_category(self):
        self.assertEqual(c.classify(record(title='Jugador',text='Nació en 1970.',categories=['Futbolistas de Bolivia']),POLICY)[0],'keep')
    def test_short_and_provenance(self):
        r=record(text='Fútbol.'); out,a=c.prepare(r,POLICY)
        self.assertEqual(a['reason'],'too_short_after_cleaning'); self.assertEqual(out['raw_sha256'],r['sha256']); self.assertEqual(out['revision_id'],r['revision_id'])
    def test_exact_duplicate(self):
        p=policy(); a,b=record(1,text='Fútbol  profesional.'),record(2,text='Fútbol profesional.')
        kept,audit=c.deduplicate([c.prepare(r,p) for r in (a,b)],p)
        self.assertEqual(len(kept),1); self.assertEqual(audit[1]['reason'],'exact_duplicate'); self.assertEqual(audit[1]['duplicate_of'],1)
    def test_near_duplicate(self):
        p=policy(); text='Fútbol ' + ' '.join('palabra'+str(i) for i in range(150))
        kept,audit=c.deduplicate([c.prepare(record(1,text=text),p),c.prepare(record(2,text=text+' final'),p)],p)
        self.assertEqual(len(kept),1); self.assertEqual(audit[1]['reason'],'near_duplicate')
    def test_distinct(self):
        p=policy(); kept,_=c.deduplicate([c.prepare(record(1,text='Fútbol club liga entrenador estadio equipo gol'),p),c.prepare(record(2,text='Fútbol selección mundial árbitro balón jugador defensa'),p)],p)
        self.assertEqual(len(kept),2)
    def test_raw_hash_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'raw'; fixture(root,[record()]); self.assertEqual(len(c.read_raw(root)[0]),1)
            (root/'articles.jsonl').write_bytes(b'bad');
            with self.assertRaisesRegex(ValueError,'hash mismatch'): c.read_raw(root)
    def test_manifest_revision_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'raw'; m=fixture(root,[record()]); m['revisions'][0]['revision_id']=999
            (root/'manifest.json').write_bytes(c.encoded_json(m))
            with self.assertRaisesRegex(ValueError,'manifest count'): c.read_raw(root)
    def test_cli_parallel_equivalence_and_raw_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/'raw'; fixture(raw,[record(1,text='Fútbol asociación '+ ' '.join('x'+str(i) for i in range(250))), record(2,title='Fútbol americano')]); before={p.name:p.read_bytes() for p in raw.iterdir()}
            manifests=[]
            for workers in (1,2):
                out=root/str(workers)
                run=subprocess.run([sys.executable,str(ROOT/'scripts/clean_football.py'),'--raw',str(raw),'--out',str(out),'--workers',str(workers),'--target-bytes','1'],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr)
                m=c.load(out/'manifest.json'); self.assertEqual(m['accepted_documents'],1); manifests.append(m)
                for name,h in m['files'].items(): self.assertEqual(c.digest((out/name).read_bytes()),h)
            self.assertEqual(manifests[0]['files'],manifests[1]['files']); self.assertEqual(before,{p.name:p.read_bytes() for p in raw.iterdir()})

if __name__=='__main__': unittest.main()
