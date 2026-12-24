"""No data or pretrained weights required. Includes a small real WP fit."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from consensusalign.core import WPConfig
from ..e2_t3_fast import ovss as fast
from .prepare import Bank, labels
from .mapping import Scorer, fit_unpaired, ridge, sample_views, shuffle
from .evaluate import alignment_metrics, geometry


def test(device):
    torch.manual_seed(17)
    m = np.full((448,448),255,dtype=np.uint8)
    m[:14,:14] = 0
    m[:14,14:28] = 170
    m[:2,14:24] = 255
    m[14:28,:14] = 1
    assert labels(m,.9,"train171")[[0,1,2,32]].tolist()==[0,-1,-1,1]
    m[0,14] = 170
    assert labels(m,.9,"train171")[1]==170
    m[:14,14:28] = 181
    assert labels(m,.9,"raw182")[1]==170
    bank = Bank(3,8,5,device)
    x = torch.randn(1,23,8,device=device)
    y = torch.tensor([[0,0,1,1,1,2,2,2,1,1,1,1,0,0,0,0,0,1,1,1,0,0,-1]])
    for i in range(0,23,4):
        bank.add(x[:,i:i+4],y[:,i:i+4])
    for c,n in enumerate(bank.count):
        expected = F.normalize(x[0,y[0].to(device)==c],dim=1)
        torch.testing.assert_close(bank.sums[c],expected.sum(0),atol=1e-5,rtol=1e-5)
        kept = bank.pool[c,:min(n,5)].float()
        assert (kept.norm(dim=1)>.99).all()
        assert (torch.cdist(kept,expected.cpu()).min(1).values<.002).all()
    views = sample_views(bank.pool,torch.from_numpy(bank.count),12,4,3)
    assert len(views)==12 and views["proto00"].shape==(3,8)
    assert alignment_metrics(torch.eye(20,device=device))["v2t"]["R@1"]==1
    assert alignment_metrics(torch.eye(20,device=device).roll(1,1))["t2v"]["R@1"]==0
    v = F.normalize(torch.randn(24,32),dim=1)
    t = F.normalize(torch.randn(24,32),dim=1)
    assert all(abs(x-1)<1e-5 for k,x in geometry(v,v).items() if k!="k")
    assert Scorer(ridge(v,t),{"mpnet":t},device).score(v.to(device)).argmax(1).cpu().equal(torch.arange(24))
    for nv,nt in [(1,1),(1,3),(12,3)]:
        a = {str(i):v.clone() for i in range(nv)}
        b = {str(i):t.clone() for i in range(nt)}
        u,w = shuffle(a,b,42)
        assert all(j.equal(u["0"]) for j in u.values())
        assert all(j.equal(w["0"]) for j in w.values())
        assert not (u["0"]@v.T).argmax(1).equal((w["0"]@t.T).argmax(1))
        state = fit_unpaired(u,w,42,8,WPConfig(num_clusters=4,num_restarts=2,batch_size=24,
                                num_iterations=2,num_workers=1,num_threads=1))
        sc = Scorer(state,b,device)
        assert sc.score(v.to(device),True).shape==(24,24)
        assert sc.maps==nv*nt
        print("native check",nv,nt,sc.error)
    z = torch.randn(2,7,32,32,device=device)
    args = (z,None,[0,224],(440,672),(128,160))
    np.testing.assert_array_equal(fast.merge_logits(*args,3,None,None),
                                  fast.merge_logits(*args,7,None,None))
    print("selftest OK")
