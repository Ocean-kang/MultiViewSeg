"""Per-image spherical k-means. No corpus or language inputs."""
import math
import numpy as np
import torch
import torch.nn.functional as F

K = 12
MODES = ("size", "random", "partition", "headmatch")


def _random(ids, n, seed, stream, device):
    # Per-image RNG is independent of batch boundaries and resumed chunks.
    rows = [np.random.default_rng([int(i), seed, stream]).random(n, dtype=np.float32)
            for i in ids]
    return torch.as_tensor(np.stack(rows), device=device)


def _repair(labels, quality):
    """Keep one pixel per occupied cluster. Move the worst remaining fits."""
    b, n = labels.shape
    idx = torch.arange(n, device=labels.device).expand(b, n)
    first = labels.new_full((b, K), n)
    first.scatter_reduce_(1, labels, idx, reduce="amin")
    empty = first.eq(n)
    # At most K-1 moves. There are always enough non-protected points.
    candidates = quality.masked_fill(idx == first.gather(1, labels), torch.inf)
    worst = candidates.topk(min(K, n), largest=False, sorted=True).indices
    target = empty.long().argsort(dim=1, descending=True, stable=True)
    new = torch.where(empty.gather(1, target), target, labels.gather(1, worst))
    return labels.scatter(1, worst, new)


def _mask(labels):
    return (labels[:, None, :] == torch.arange(K, device=labels.device)[None, :, None]).float()


def _pool(mask, patches):
    return (mask @ patches) / mask.sum(2, keepdim=True)


@torch.no_grad()
def group(patches, ids, modes=("size",), seed=123, steps=20, attention=None):
    """Return mode -> (raw-feature means, patch labels in that mode's order)."""
    if patches.ndim != 3 or len(ids) != len(patches) or patches.size(1) < K:
        raise ValueError("Expected [B,N>=12,D] and a matching list of image IDs")
    if not modes or set(modes) - set(MODES) or steps < 1:
        raise ValueError("Invalid modes or iterations")
    p = patches.float()
    if not torch.isfinite(p).all():
        raise ValueError("Non-finite patch tokens")
    b, n, _ = p.shape
    x = F.normalize(p, dim=-1)
    u = _random(ids, K, seed, 0, p.device)
    batch = torch.arange(b, device=p.device)
    dist = x.new_ones(b, n)
    centers = []
    for j in range(K):
        # D^2 on the unit sphere is proportional to 1 - cosine.
        cdf = dist.cumsum(1)
        index = torch.searchsorted(cdf, u[:, j:j+1] * cdf[:, -1:], right=True)
        center = x[batch, index.flatten().clamp_max(n-1)]
        centers.append(center)
        delta = (1 - torch.bmm(x, center.unsqueeze(2)).squeeze(2)).clamp_min_(0)
        dist = delta if j == 0 else torch.minimum(dist, delta)
    centers = torch.stack(centers, dim=1)
    for _ in range(steps):
        quality, labels = (x @ centers.transpose(1, 2)).max(2)
        labels = _repair(labels, quality)
        mask = _mask(labels)
        centers = F.normalize(mask @ x, dim=2)

    means = _pool(mask, p)
    size = mask.sum(2).argsort(dim=1, descending=True, stable=True)
    out = {}
    for mode in modes:
        order = size
        if mode == "random":
            order = _random(ids, K, seed, 1, p.device).argsort(1)
        if mode == "headmatch":
            from scipy.optimize import linear_sum_assignment
            if attention is None or attention.shape != (b, K, n):
                raise ValueError("HeadMatch requires [B,12,N] CLS-to-patch attention")
            mass = attention.float() @ mask.transpose(1, 2)
            cols = [linear_sum_assignment(-s)[1] for s in mass.cpu().numpy()]
            order = torch.as_tensor(np.stack(cols), device=p.device)
        z = order.argsort(1).gather(1, labels)
        tokens = means[batch[:, None], order]
        if mode == "partition":
            perm = _random(ids, n, seed, 2, p.device).argsort(1)
            z = z.gather(1, perm)
            tokens = _pool(_mask(z), p)
        out[mode] = tokens, z
    return out


def diagnostics(p, tokens, z):
    """One row per image. Fragmentation is a 4-neighbour boundary fraction."""
    b, n, d = p.shape
    side = math.isqrt(n)
    grid = z.reshape(b, side, side)
    edge = ((grid[:, 1:] != grid[:, :-1]).float().mean((1, 2)) +
            (grid[:, :, 1:] != grid[:, :, :-1]).float().mean((1, 2))) / 2
    count = _mask(z).sum(2)
    freq = count / n
    f = F.normalize(tokens.float(), dim=2)
    pair = f @ f.transpose(1, 2)
    off = ~torch.eye(K, device=z.device, dtype=torch.bool)
    intra = (F.normalize(p.float(), dim=2) * f.gather(1, z[..., None].expand(-1,-1,d))).sum(2)
    return torch.stack([1 - pair[:, off].mean(1), intra.mean(1),
                        -(freq * freq.log()).sum(1) / math.log(K),
                        count.min(1).values, freq.max(1).values,
                        count.eq(1).float().mean(1), edge], 1)


METRICS = ["pair_cosine_distance", "intra_cosine", "size_entropy_normalized",
           "min_size", "max_fraction", "singleton_fraction", "boundary_fraction"]
