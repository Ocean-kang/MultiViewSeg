"""FP32 patch-only affinity. Process one physical head at a time."""
import torch
from torch.nn import functional as F


def affinity(k):
    k = k.float()
    return ((k @ k.transpose(-1, -2)) * (k.size(-1)**-0.5)).softmax(-1)


def pool(a, keys, patches):
    # Associativity avoids materializing all 12 dense feature maps.
    weights = torch.cat([a[:, i:i+1].float() @ affinity(k)
                         for i, k in enumerate(keys.unbind(1))], dim=1)
    out = F.normalize(weights @ patches.float(), dim=-1)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite SHA features")
    return out


def dense(scorer, patches, keys, normalize):
    b, n, d = patches.shape
    if set(scorer.head_names) != {f'dinov2_b_head{i:02d}' for i in range(12)}:
        raise ValueError(f'Unexpected physical head IDs: {scorer.head_names}')
    if len(scorer.maps) != 36:
        raise ValueError('Expected head-major 12 x 3 maps')
    total = None
    for pos, name in enumerate(scorer.head_names):
        h = int(name[-2:])
        x = (affinity(keys[:, h]) @ patches.float()).reshape(-1, d)
        for mx, w, q in scorer.maps[3*pos:3*pos+3]:
            s = F.normalize(normalize(x, mx) @ w, dim=-1) @ q.T
            total = s if total is None else total + s
    return (total / 36).reshape(b, n, -1)
