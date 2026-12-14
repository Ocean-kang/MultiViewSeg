"""Synthetic check: streamed fusion == the explicit mean of 36 native maps."""
import unittest
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from consensusalign._wp.linalg import center_and_normalize
from ovss.attention_consensus.e2_t3.dense_mapping import DenseScorer

class TestDense(unittest.TestCase):
    def test_exact_score_fusion(self):
        g=torch.Generator().manual_seed(42)
        heads=[f'head{i:02d}' for i in range(12)]
        texts=['mpnet','clip_vitl14','distilroberta']
        dim=768; c=3
        weights={}
        for h in heads:
            for t in texts:
                # Distinct diagonal maps and means, cheap synthetic 768-D case.
                weights[h,t]=SimpleNamespace(mean_x=torch.randn(1,dim,generator=g),mean_y=torch.randn(1,dim,generator=g),weight=torch.diag(torch.randn(dim,generator=g)))
        model=SimpleNamespace(state={'vision':{'order':heads},'text':{'order':texts}},interface=lambda h,t:weights[h,t])
        q={t:F.normalize(torch.randn(c,dim,generator=g),dim=-1) for t in texts}
        patches=torch.randn(2,4,dim,generator=g)
        scorer=DenseScorer(model,q,'cpu')
        got=scorer.score(patches)
        ref=[]
        for (h,t),m in weights.items():
            ref.append(F.normalize(center_and_normalize(patches,m.mean_x)@m.weight,dim=-1)@center_and_normalize(q[t],m.mean_y).T)
        self.assertEqual(got.shape,(2,4,c))
        torch.testing.assert_close(got,torch.stack(ref).mean(0),atol=1e-6,rtol=1e-5)
        with self.assertRaises(ValueError): DenseScorer(model,{'mpnet':q['mpnet']},'cpu')

if __name__=='__main__': unittest.main()
