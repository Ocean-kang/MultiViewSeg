from types import SimpleNamespace
import torch
import torch.nn.functional as F
from .sha import pool, dense

def main():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    p = torch.randn(2, 9, 16)
    k = torch.randn(2, 12, 9, 4)
    a = torch.randn(2, 12, 9).softmax(-1)
    z = (k @ k.transpose(-1,-2) / 2).softmax(-1) @ p[:, None]
    ref = F.normalize((a[...,None] * z).sum(2), dim=-1)
    torch.testing.assert_close(pool(a,k,p), ref)
    order = torch.randperm(12).tolist()
    scorer = SimpleNamespace(head_names=[f'dinov2_b_head{h:02d}' for h in order], maps=[])
    def norm(x, m):
        return F.normalize(x-m, dim=-1)
    expected = []
    for h in order:
        for _ in range(3):
            m,w,q = torch.randn(16), torch.randn(16,16), torch.randn(5,16)
            scorer.maps.append((m,w,q))
            expected.append(F.normalize(norm(z[:,h],m) @ w, dim=-1) @ q.T)
    torch.testing.assert_close(dense(scorer,p,k,norm), torch.stack(expected).mean(0))
    from .views import encode_views
    att = torch.nn.Identity()
    att.num_heads = 12
    att.qkv = torch.nn.Linear(768, 2304)
    x = torch.randn(2, 14, 768)
    patches = torch.randn(2, 9, 768)
    def forward(images):
        att(images)
        return dict(x_norm_patchtokens=patches, x_norm_clstoken=images[:,0])
    model = SimpleNamespace(forward_features=forward)
    args = (model, att, x, torch.device("cpu"))
    out = encode_views(*args)
    _, key = encode_views(*args, dense=True)
    q, kk, _ = att.qkv(x).reshape(2,14,3,12,64).permute(2,0,3,1,4).unbind(0)
    torch.testing.assert_close(key, kk[:,:,5:])
    prob = ((q[:,:,0:1] @ key.transpose(-2,-1))/8).softmax(-1)
    wp = ((key @ key.transpose(-2,-1))/8).softmax(-1) @ patches[:,None]
    torch.testing.assert_close(out[:,2:].float(), F.normalize((prob @ wp).squeeze(2),dim=-1), atol=1e-4, rtol=0.001)
    assert not att._forward_pre_hooks
    print("PASS: mock DINO forward, CLS + four registers excluded, hook cleanup")
    print("PASS: a(WP)=(aW)P and shuffled 12x3 dense fusion")

if __name__ == '__main__':
    main()
