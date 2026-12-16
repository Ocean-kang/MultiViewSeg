import unittest
from types import SimpleNamespace
import torch
from torch import nn
from ovss.attention_consensus.e2_v2_t3.dinov3_backend import cls_patch_attention
from ovss.attention_consensus.e2_v2_t3.dense_mapping import restrict, upsample, equal_fusion, score_branches
from ovss.attention_consensus.e2_v2_t3.protocol import V2,V3


class FakeAttention(nn.Module):
    num_heads=12
    scale=64**-0.5
    def __init__(self):
        super().__init__(); self.qkv=nn.Linear(768,2304,bias=False)
    def apply_rope(self,q,k,rope):
        sin,cos=rope
        def rotate(x):
            pre,p=x[:,:,:5],x[:,:,5:]; a,b=p.chunk(2,dim=-1)
            return torch.cat((pre,p*cos+torch.cat((-b,a),dim=-1)*sin),dim=2)
        return rotate(q),rotate(k)


class ProtocolTests(unittest.TestCase):
    def test_attention_matches_full_reference(self):
        torch.manual_seed(3)
        m=FakeAttention().eval(); x=torch.randn(2,12,768)
        theta=torch.randn(7,32); theta=torch.cat((theta,theta),dim=-1)
        rope=(theta.sin(),theta.cos())
        got=cls_patch_attention(m,x,rope,7)
        q,k,_=(t.transpose(1,2) for t in m.qkv(x).reshape(2,12,3,12,64).unbind(2))
        q,k=m.apply_rope(q,k,rope)
        full=(q@k.transpose(-2,-1)*m.scale).softmax(-1)[:,:,0,5:]
        expected=full/full.sum(-1,keepdim=True)
        torch.testing.assert_close(got,expected)
        torch.testing.assert_close(got.sum(-1),torch.ones(2,12))
        no_rope=cls_patch_attention(m,x,(torch.zeros_like(theta),torch.ones_like(theta)),7)
        self.assertGreater(float((got-no_rope).abs().max().detach()),1e-4)
    def test_missing_rope_rejected(self):
        with self.assertRaises(ValueError): cls_patch_attention(FakeAttention(),torch.randn(1,12,768),None,7)
    def test_restrict_preserves_original(self):
        model=SimpleNamespace(state={'vision':{'order':V2+V3},'text':{}},interface=lambda h,t:(h,t))
        v2=restrict(model,V2); v3=restrict(model,V3)
        self.assertEqual(v2.state['vision']['order'],V2); self.assertEqual(v3.state['vision']['order'],V3)
        self.assertEqual(len(model.state['vision']['order']),24)
        self.assertEqual(v3.interface(V3[0],'mpnet'),(V3[0],'mpnet'))
        with self.assertRaises(ValueError): restrict(model,['bad'])
    def test_spatial_fusion_and_routing(self):
        class Encoder:
            def __init__(self,grid,v): self.grid,self.v=grid,v
            def encode(self,x,need_attention):
                assert not need_attention
                return torch.full((len(x),self.grid**2,768),self.v),None
        class Scorer:
            def __init__(self,grid,v): self.grid,self.v=grid,v
            def score(self,p):
                assert p.shape[1]==self.grid**2 and torch.all(p==self.v)
                return p[:,:,:2]
        x=torch.zeros(1,3,448,448)
        a=(Encoder(32,1.),Scorer(32,1.),32); b=(Encoder(28,3.),Scorer(28,3.),28)
        y=score_branches([a,b],x)
        self.assertEqual(tuple(y.shape),(1,2,448,448)); torch.testing.assert_close(y,torch.full_like(y,2.))
        z=score_branches([a],x); torch.testing.assert_close(z,torch.ones_like(z))
        with self.assertRaises(ValueError): upsample(torch.ones(1,9,2),28)
        with self.assertRaises(ValueError): equal_fusion([torch.ones(1),torch.ones(2)])

if __name__=='__main__': unittest.main()
