"""Step20. Fit only on the visual training partition. No text or labels."""
import itertools
import numpy as np

H, K = 12, 5
GLOBAL = ("global_medoid", "global_mean", "random_mean")
INSTANCE = ("instance_medoid", "instance_mean", "instance_mean_aligned")
COMB = np.array(list(itertools.combinations(range(H), K)))
PERM = np.array(list(itertools.permutations(range(K))))
EYE = np.eye(K, dtype=np.float32)


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or (n <= 1e-10).any():
        raise ValueError("Nonfinite or zero feature/cluster mean. Check the cache.")
    return x / n


def _distance(u):
    d = np.clip(1 - u @ u.swapaxes(-1, -2), 0, 2)
    d[:, np.arange(H), np.arange(H)] = 0
    return d


def _solve(d):
    """Exact 12 choose 5. Break ties lexicographically, keep each center in its group."""
    cost = np.zeros((len(d), len(COMB)), np.float64)
    for h in range(H):
        cost += d[:, h, COMB].min(axis=-1)
    centers = COMB[cost.argmin(axis=1)]
    rows = np.arange(len(d))[:, None]
    labels = d[rows, centers].argmin(axis=1)
    labels[rows, centers] = np.arange(K)
    return centers, labels


def _align(labels, reference):
    # Exactly solve the 5x5 assignment by checking 120 permutations, no SciPy.
    a, b = EYE[reference], EYE[labels]
    overlap = a.T @ b
    score = overlap / (a.sum(0)[:, None] + b.sum(1)[:, None, :] - overlap)
    order = PERM[score[:, np.arange(K), PERM].sum(-1).argmax(1)]
    return np.take_along_axis(order.argsort(1), labels, axis=1)


def _slices(x, batch):
    if len(x.shape) != 3 or x.shape[1] != H or not len(x) or batch <= 0:
        raise ValueError("Expected nonempty [N,12,D] and a positive batch size")
    for i in range(0, len(x), batch):
        yield slice(i, i + batch)


def fit(train, seed=0, batch=128):
    """train: numpy or torch [N,12,D] in original H00..H11 order."""
    total = np.zeros((H, H), np.float64)
    for s in _slices(train, batch):
        total += _distance(_unit(_array(train[s]))).sum(axis=0, dtype=np.float64)
    distance = total / len(train)
    centers, labels = _solve(distance[None])
    random_labels = np.random.default_rng(seed).permutation(labels[0])
    return dict(version=1, n_train=len(train), dim=train.shape[2], seed=int(seed),
                centers=centers[0].tolist(), labels=labels[0].tolist(),
                random_labels=random_labels.tolist(), distance=distance.tolist())


def _reduce(x, u, plan, mode):
    ref = np.asarray(plan["labels"])
    ids = np.asarray(plan["centers"])
    if mode in INSTANCE:
        ids, labels = _solve(_distance(u))
        if mode == "instance_mean_aligned":
            labels = _align(labels, ref)
    elif mode in GLOBAL:
        labels = np.broadcast_to(plan["random_labels"] if mode == "random_mean" else ref,
                                 (len(x), H))
        ids = np.broadcast_to(ids, (len(x), K))
    else:
        raise ValueError(f"Unknown mode {mode}")
    if mode.endswith("medoid"):
        # Keep original vectors, exactly like selecting heads for HISD.
        out = x[np.arange(len(x))[:, None], ids]
    else:
        out = _unit(EYE[labels].transpose(0, 2, 1) @ u)
    return out, labels, ids


def _metrics(u, y, labels):
    """Per-image diagnostics. Effective rank uses singular values of the 5 unit rows."""
    v = _unit(y)
    gram = v @ v.transpose(0, 2, 1)
    err = (1 - (u @ v.transpose(0, 2, 1)).max(-1)).clip(0, 2).mean(1)
    inter = (1 - gram[:, TRIU[0], TRIU[1]]).clip(0, 2).mean(1)
    sv = np.linalg.eigvalsh(gram.astype(np.float64)).clip(min=0) ** 0.5
    p = sv / sv.sum(1, keepdims=True)
    rank = np.exp(-(p * np.log(p.clip(min=1e-15))).sum(1))

    d, membership = _distance(u), EYE[labels]
    size = membership.sum(1)[:, None, :]
    sums = d @ membership
    own = membership.astype(bool)
    n = (size * membership).sum(2) - 1
    own_sum = (sums * membership).sum(2)
    intra = own_sum.sum(1) / n.sum(1)
    a = own_sum / n.clip(min=1)
    b = np.where(own, np.inf, sums / size).min(2)
    sil = np.where(n > 0, (b-a) / np.maximum(a, b).clip(min=1e-12), 0)
    return np.stack((err, intra, inter, sil.mean(1), rank), axis=1)


TRIU = np.triu_indices(K, 1)
METRICS = ("representation_error", "intra_distance", "inter_distance",
           "silhouette", "effective_rank")


def transform(heads, plan, mode="global_mean", batch=128, *, out=None, stats=None):
    """Return [N,5,D] preserving input order. Optional float32 memmap and stats dict."""
    if plan["version"] != 1 or heads.shape[-1] != plan["dim"]:
        raise ValueError("Plan version or feature dimension mismatch")
    torch_input = hasattr(heads, "detach")
    if out is None:
        if torch_input:
            out = heads.new_empty((len(heads), K, plan["dim"]))
        else:
            out = np.empty((len(heads), K, plan["dim"]), np.float32)
    if tuple(out.shape) != (len(heads), K, plan["dim"]):
        raise ValueError("Bad output shape")
    total = np.zeros(len(METRICS))
    counts = np.zeros((K, H), np.int64)
    for s in _slices(heads, batch):
        x = _array(heads[s])
        u = _unit(x)
        y, labels, _ = _reduce(x, u, plan, mode)
        if hasattr(out, "copy_"):
            import torch
            out[s].copy_(torch.from_numpy(y))
        else:
            out[s] = y
        if stats is not None:
            total += _metrics(u, y, labels).sum(0, dtype=np.float64)
            counts += EYE[labels].sum(0, dtype=np.int64).T
    if stats is not None:
        stats.update(dict(zip(METRICS, (total / len(heads)).tolist())))
        stats.update(mode=mode, n=len(heads), slot_head_counts=counts.tolist(),
                     mean_cluster_sizes=(counts.sum(1) / len(heads)).tolist())
    return out
