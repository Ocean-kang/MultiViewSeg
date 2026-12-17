import sys
import types
import unittest
from unittest.mock import patch
import torch
from ovss.attention_consensus.e2_t3_full.protocol import select_rows, fitting_data_overlap


class ProtocolTest(unittest.TestCase):
    def test_full_82783(self):
        n=82783
        v,t,r=select_rows(n,734796314)
        self.assertEqual(r['intersection'],n)
        self.assertEqual(r['overlap_ratio'],1)
        self.assertEqual(len(v),n); self.assertEqual(len(t),n)
        self.assertTrue(torch.equal(v.sort().values,torch.arange(n)))
        self.assertTrue(torch.equal(t.sort().values,torch.arange(n)))
        self.assertFalse(torch.equal(v,t))
        vv,tt,_=select_rows(n,734796314)
        self.assertTrue(torch.equal(v,vv)); self.assertTrue(torch.equal(t,tt))
        v2,t2,_=select_rows(n,576165995)
        self.assertFalse(torch.equal(v,v2)); self.assertFalse(torch.equal(t,t2))

    def test_half_ablation(self):
        for n in (100,101):
            for rho in (0,.25,.5,.75,1):
                v,t,r=select_rows(n,123,'half',rho)
                self.assertEqual(len(v),n//2); self.assertEqual(len(t),n//2)
                self.assertEqual(r['intersection'],round(n//2*rho))
                base=torch.randperm(n,generator=torch.Generator().manual_seed(123))[:n//2]
                self.assertEqual(set(v.tolist()),set(base.tolist()))

    def test_invalid(self):
        for args in ((100,1,'full',.5),(100,1,'half',-1),(100,1,'half',float('nan')),(2,1,'full',1)):
            with self.assertRaises(ValueError): select_rows(*args)

    def test_loader_contract(self):
        n=40
        manifest={'layout':'paired-corpus','experiment':'e2_t3',
                  'vision':{f'dinov2_b_head{i:02d}':{'view':i} for i in range(12)},
                  'text':{name:{'view':i} for i,name in enumerate(('mpnet','clip_vitl14','distilroberta'))}}
        fake=types.ModuleType('consensusalign.data')
        fake.load_features=lambda spec,idx: idx[:,None].float().expand(-1,768)+spec['view']*100
        with patch.dict(sys.modules,{'consensusalign.data':fake}):
            data,report=fitting_data_overlap(manifest,n,123,'full',1,n)
            with self.assertRaises(ValueError): fitting_data_overlap(manifest,n,123,'full',1,n+1)
        v,t,_=select_rows(n,123)
        self.assertEqual(set(data),{'vision','text'})
        for mod,order in [('vision',v),('text',t)]:
            for name,x in data[mod].items():
                self.assertTrue(torch.equal(x[:,0],order.float()+manifest[mod][name]['view']*100))
        self.assertEqual(report['num_pairs'],0)
        self.assertNotIn('rows',report)

if __name__=='__main__': unittest.main()
