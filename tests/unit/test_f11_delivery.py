import json, sys, tempfile, unittest, subprocess, zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import f11_delivery as f

class Delivery(unittest.TestCase):
    def test_safe_path(self):
        for n in ('../x','/x','x\\y','a/../b','a//b','C:/x','a/./b'):
            self.assertFalse(f.safe(n),n)
        self.assertTrue(f.safe('a/b.txt'))
    def test_newline_pin(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'foo.txt').write_bytes(b'a\r\n');self.assertEqual(f.exact(p,'foo.txt',f.sha(b'a\n')),(b'a\n',True))
            (p/'data').mkdir();(p/'data/foo.txt').write_bytes(b'a\r\n')
            with self.assertRaises(ValueError):f.exact(p,'data/foo.txt',f.sha(b'a\n'))
    def test_shallow_clone_restore(self):
        with tempfile.TemporaryDirectory() as td:
            t=Path(td);root=t/'repo';root.mkdir()
            def git(*args):return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.STDOUT,text=True).strip()
            git('init','-b','main');git('config','user.email','fixture@example.org');git('config','user.name','Fixture');git('config','core.autocrlf','false')
            (root/'docs/evidence').mkdir(parents=True);(root/'inputs').mkdir();(root/'data').mkdir();files={}
            for i in range(343):
                n=f'inputs/{i:03}.txt';b=f'{i}\n'.encode();(root/n).write_bytes(b);files[n]=f.sha(b)
            (root/'data/external.bin').write_bytes(b'\x00\x01');files['data/external.bin']=f.sha(b'\x00\x01')
            pin={'status':'PASS','bundle_members_sha256':files};(root/f.PIN).write_text(json.dumps(pin));git('add','docs','inputs');git('commit','-m','fixture');base=git('rev-parse','HEAD');git('switch','-c','feature/final-delivery')
            with patch.multiple(f,BASE=base,PIN_SHA=f.sha(f.canon(pin))):
                bundle=t/'bundle.zip';f.pack(root,bundle);restore=t/'restored';f.restore(bundle,restore);self.assertEqual(f.git(restore,'rev-parse','HEAD'),base);self.assertEqual((restore/'data/external.bin').read_bytes(),b'\x00\x01')
                bad=t/'bad.zip'
                with zipfile.ZipFile(bundle) as z,zipfile.ZipFile(bad,'w') as w:
                    for n in z.namelist():w.writestr(n,b'bad' if n=='assets/data/external.bin' else z.read(n))
                with zipfile.ZipFile(bad) as z:
                    with self.assertRaises(ValueError):f.verify_archive(z)
if __name__=='__main__':unittest.main()
