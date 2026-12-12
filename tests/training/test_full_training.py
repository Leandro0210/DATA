import copy
import csv
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import train_full_gpu as f

class TestFullTraining(unittest.TestCase):
    def setUp(self):
        self.cfg=f.check_sources()
        self.baseline={'step':0,'val_loss':7.0,'perplexity':math.exp(7.0)}
        self.rows=[{'step':s,'train_loss':3.0,'val_loss':v,'val_perplexity':math.exp(v),
                    'lr':f.trainer.lr_at(s-1,self.cfg['training']),'elapsed_s':float(s),
                    'tokens_seen':s*32*256,'amp_skipped_steps':1} for s,v in [(250,4.0),(500,3.5),(750,3.8)]]
        self.summary={'completed_steps':750,'mode':'base','parameters':f.PARAMETERS,'best_step':500,
                      'best_val_loss':3.5,'best_val_perplexity':math.exp(3.5),'amp_skipped_steps':1}
    def test_best_is_not_last(self):
        self.assertEqual(f.check_history(self.rows,self.baseline,self.summary,[250,500,750],self.cfg)['step'],500)
    def test_wrong_best(self):
        self.summary['best_step']=750
        with self.assertRaises(ValueError):f.check_history(self.rows,self.baseline,self.summary,[250,500,750],self.cfg)
    def test_bad_history(self):
        for key,value in [('val_loss',float('nan')),('tokens_seen',1),('val_perplexity',1),('lr',1),('amp_skipped_steps',251)]:
            rows=copy.deepcopy(self.rows);rows[0][key]=value
            with self.assertRaises(ValueError):f.check_history(rows,self.baseline,self.summary,[250,500,750],self.cfg)
    def test_missing_step(self):
        with self.assertRaises(ValueError):f.check_history(self.rows[1:],self.baseline,self.summary,[250,500,750],self.cfg)
    def test_chunk_boundaries(self):
        for n in (250,500,3000):f.valid_stop(n)
        for n in (0,8,249,2501,3250):
            with self.assertRaises(ValueError):f.valid_stop(n)
    def test_pinned_sources(self):
        self.assertEqual(self.cfg['training']['steps'],3000)
        self.assertEqual(self.cfg['training']['batch'],32)
        self.assertTrue(self.cfg['training']['amp'])

    def test_audit_checkpoint_bytes(self):
        try: import torch
        except ImportError: self.skipTest('torch required')
        class Tiny(torch.nn.Module):
            def __init__(self,cfg):
                super().__init__(); self.weight=torch.nn.Parameter(torch.tensor([1.,2.]))
            def num_parameters(self): return 2
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=Tiny(None); state=model.state_dict()
            identity={'model':self.cfg['model'],'training':self.cfg['training'],
                      'dataset_manifest_sha256':f.DATA_SHA,'model_blob':f.trainer.MODEL_BLOB,
                      'device':'cuda','smoke':False,'trainer_sha256':f.SOURCE_SHA['scripts/train_transformer.py'],
                      'sampler_sha256':f.SOURCE_SHA['scripts/training_data.py']}
            summary=dict(self.summary, parameters=2, identity=identity, train_tokens=872312,
                         val_tokens=48125, train_windows=855928, val_windows=47101)
            ckpt={'identity':identity,'history':self.rows,'step':750,'best':3.5,'best_step':500,
                  'skipped':1,'model':state,'best_model':state}
            best={'step':500,'val_loss':3.5,'config':self.cfg['model'],'model':state}
            for name,obj,key in [('ckpt.pt',ckpt,'checkpoint_sha256'),('best.pt',best,'best_sha256')]:
                torch.save(obj,root/name); summary[key]=f.sha((root/name).read_bytes())
            for name,obj in [('summary.json',summary),('config.json',identity),('history.json',self.rows),('baseline.json',self.baseline)]:
                (root/name).write_text(json.dumps(obj),encoding='utf-8')
            with (root/'losses.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
            with patch.object(f,'PARAMETERS',2),patch.object(f.trainer,'load_model',return_value=SimpleNamespace(TinyLLM=Tiny,Config=lambda **kw:kw)):
                report=f.audit(root,[250,500,750],self.cfg)
                self.assertEqual(report['best_step'],500);self.assertEqual(report['optimizer_updates'],749)
                best['model']={'weight':torch.tensor([3.,2.])};torch.save(best,root/'best.pt')
                with self.assertRaises(ValueError):f.audit(root,[250,500,750],self.cfg)

if __name__=='__main__': unittest.main()
