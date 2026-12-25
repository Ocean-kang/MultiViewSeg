"""Synthetic checks. No download or dataset needed."""
import math

import torch
import torch.nn.functional as F

from .features import ARMS, pool, weights


@torch.inference_mode()
def test(device):
    torch.manual_seed(26)
    x = torch.randn(2, 1024, 768, device=device)
    s = torch.randn(2, 12, 1024, device=device)
    base = s.softmax(-1)
    stats = {}
    for a, t in ARMS.items():
        w = weights(s, a)
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))
        ref = base.softmax(-1) if t is None else F.normalize(base.pow(1/t), p=1, dim=-1)
        torch.testing.assert_close(w, ref)
        f, m = pool(x, s, a)
        torch.testing.assert_close(f, F.normalize(w @ x, dim=-1))
        assert m.shape == (2, 3) and torch.isfinite(m).all()
        stats[a] = m.mean(0)
    for col in (0, 1):
        vals = [float(stats[a][col]) for a in ("t025","t05","t075","raw","t15","t2","double")]
        assert all(l < r for l, r in zip(vals, vals[1:])), vals
    f, m = pool(x, torch.zeros_like(s), "raw")
    torch.testing.assert_close(f[:, 0], F.normalize(x.mean(1), dim=-1))
    torch.testing.assert_close(m, m.new_tensor([[1.,1024.,0.]]).expand_as(m), atol=1e-5, rtol=1e-5)
    assert weights(s, "double").max() <= math.e / (1023 + math.e)
    print("Step26 pooling tests passed", device)
