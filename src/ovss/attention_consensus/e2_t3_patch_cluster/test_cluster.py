"""Run standalone in the existing conda environment."""
import torch
from cluster import group, diagnostics, _mask, K


def test(device):
    torch.manual_seed(7)
    p = torch.randn(2, 1024, 768, device=device)
    ids = [417, 801]
    modes = ("size", "random", "partition")
    results = group(p, ids, modes)
    s, z = results["size"]
    r, zr = results["random"]
    q, zq = results["partition"]
    sizes = _mask(z).sum(-1)
    assert (sizes > 0).all() and (sizes[:, 1:] <= sizes[:, :-1]).all()
    assert torch.equal(sizes, _mask(zq).sum(-1)) and not torch.equal(zq, z)
    assert torch.equal(r.sort(1).values, s.sort(1).values)
    assert torch.equal(group(p.flip(0), ids[::-1])["size"][1].flip(0), z)
    for t, labels in results.values():
        assert t.shape == (2, 12, 768)
        assert torch.isfinite(diagnostics(p, t, labels)).all()
        for i in range(K):
            torch.testing.assert_close(p[0, labels[0] == i].mean(0), t[0,i],
                                       atol=3e-6, rtol=2e-5)
    for n in (12, 64):
        constant = torch.ones(2, n, 13, device=device)
        a, b = group(constant, ids, steps=2)["size"]
        assert (_mask(b).sum(-1) > 0).all() and (a == 1).all()
    # Separated orthogonal features must recover exactly the original groups.
    toy = torch.eye(K, device=device).repeat_interleave(4, 0)[None]
    a, b = group(toy, [99], steps=4)["size"]
    assert (a.max(2).values == 1).all() and b.unique().numel() == K
    try:
        import scipy.optimize
    except ImportError:
        print("SKIP optional headmatch (no SciPy)")
    else:
        h, _ = group(p, ids, ("headmatch",), attention=_mask(z).flip(1))["headmatch"]
        torch.testing.assert_close(h, s.flip(1))
        print("PASS headmatch")
    print("PASS", device, "1024x768, means, order, identical sizes, empty repair, toy recovery")


if __name__ == "__main__":
    torch.set_num_threads(2)
    test("cpu")
    if torch.cuda.is_available():
        test("cuda")
