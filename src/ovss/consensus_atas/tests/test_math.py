import unittest
import torch
import torch.nn.functional as F
from ovss.consensus_atas.models import Adapter, NativeProjection
from ovss.consensus_atas.losses import contrastive, selective_pool, affinity_loss, pooling_stats

class TestMath(unittest.TestCase):
    def test_identity(self):
        a=Adapter(8,4); p=torch.randn(2,7,8)
        self.assertTrue(torch.equal(a(p),p))
        self.assertTrue(torch.equal(Adapter(8,enabled=False)(p),p))

    def test_losses(self):
        torch.manual_seed(2)
        a=Adapter(8,4); p=torch.randn(3,7,8)
        z=F.normalize(torch.randn(3,8),dim=-1)
        q=F.normalize(a(p),dim=-1); u,w=selective_pool(q,z)
        self.assertTrue(torch.allclose(w.sum(1),torch.ones(3)))
        self.assertAlmostEqual(affinity_loss(p,p).item(),0.)
        loss=contrastive(u,z,1.)+affinity_loss(q,p)
        loss.backward(); self.assertGreater(a.net[-1].weight.grad.norm().item(),0.)
        _,uniform=selective_pool(q,z,uniform=True)
        self.assertAlmostEqual(pooling_stats(uniform,q)['effective_patches'],7.,places=5)

    def test_native_parity_and_gradient(self):
        from consensusalign.core import NativeMap
        torch.manual_seed(0)
        ref=NativeMap(torch.randn(1,8),torch.randn(1,6),torch.randn(8,6))
        x=torch.randn(4,8,requires_grad=True); y=torch.randn(5,6)
        for mode in ('legacy','normalized'):
            m=NativeProjection(ref,mode)
            expected=ref.similarity(x,y) if mode=='legacy' else ref.similarity(F.normalize(x,dim=-1),F.normalize(y,dim=-1))
            actual=m.similarity(x,y)
            torch.testing.assert_close(actual,expected)
            actual.sum().backward(); self.assertGreater(x.grad.norm().item(),0.)
            self.assertEqual(len(list(m.parameters())),0)
            x.grad=None
        x3=x.detach().reshape(2,2,8).requires_grad_(); m.visual(x3).sum().backward(); self.assertIsNotNone(x3.grad)

if __name__=='__main__': unittest.main()
