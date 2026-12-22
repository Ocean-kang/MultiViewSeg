"""E2-T3 validation only. Keep head/text rows and COCO caption owners separate."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F
from consensusalign.core import ConsensusAlign
from consensusalign.data import read_manifest, read_tensor, reduce_embeddings
from consensusalign.evaluation import alignment_metrics, retrieval_metrics
from consensusalign._wp.linalg import center_and_normalize as center
from consensusalign._wp.randomness import Randomness
from ..common import validate_manifest_identity, write_json

KS = (1, 5, 10)


def ranks(x, y, seed, block):
    n = len(x)
    rng = Randomness(seed)
    ix, iy = rng.permutation(n), rng.permutation(n)
    partner = torch.argsort(iy)[ix].to(x.device)
    x, y = x[ix.to(x.device)], y[iy.to(y.device)]
    parts = []
    for i in range(0, n, block):
        s = x[i:i+block] @ y.T
        truth = s.gather(1, partner[i:i+block, None])
        # Twice the zero-based midrank, accumulated in integer arithmetic.
        parts.append(2 * (s > truth).sum(1) + (s == truth).sum(1) - 1)
    r = torch.cat(parts).double().mean().item() / 2
    return {"foscttm": r / (n-1), "mean_rank": r + 1}


def candidates(n, m, device):
    shape = n, min(11, m)
    return (torch.full(shape, -torch.inf, device=device),
            torch.zeros(shape, dtype=torch.long, device=device))


def merge(state, scores, first, offset):
    sl = slice(first, first + len(scores))
    values, indices = state
    k = values.shape[1]
    v, j = scores.topk(min(k, scores.shape[1]), dim=1)
    both = torch.cat((values[sl], v), 1)
    ids = torch.cat((indices[sl], j + offset), 1)
    values[sl], order = both.topk(k, dim=1)
    indices[sl] = ids.gather(1, order)


def repair(state, x, y, block=64):
    # A tie can change recall only when it crosses one of the three cutoffs.
    # Rebuild affected rows, then use the original CPU argsort on all columns.
    v, ids = state
    tied = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for k in KS:
        if k < v.shape[1]:
            tied |= v[:, k-1] == v[:, k]
    rows = tied.nonzero().flatten()
    for i in range(0, len(rows), block):
        take = rows[i:i+block]
        full = (x[take] @ y.T).cpu()
        ids[take] = full.argsort(1, descending=True)[:, :ids.shape[1]].to(x.device)
    return ids, len(rows)


def sorted_retrieval(x, y, owners, block):
    """Conservative mode preserves full CPU argsort and both query passes."""
    result = {}
    for side, q, bank in (("i2t", x, y), ("t2i", y, x)):
        hits = []
        for i in range(0, len(q), block):
            query = q[i:i+block]
            score = (query @ bank.T if side == "i2t" else (bank @ query.T).T)
            ranked = score.cpu().argsort(1, descending=True)[:, :10].contiguous().to(x.device)
            if side == "i2t":
                hits.append(owners[ranked] == torch.arange(i,i+len(query),device=x.device)[:,None])
            else:
                hits.append(ranked == owners[i:i+block,None])
        matches = torch.cat(hits)
        for k in KS:
            result[f"{side}_R@{k}"] = matches[:, :k].any(1).sum().item() / len(q)
    return result


def retrieve(x, y, owners, bi, bt):
    a, b = candidates(len(x), len(y), x.device), candidates(len(y), len(x), x.device)
    for i in range(0, len(x), bi):
        for j in range(0, len(y), bt):
            scores = x[i:i+bi] @ y[j:j+bt].T
            merge(a, scores, i, j)
            merge(b, scores.T.contiguous(), j, i)
    ia, na = repair(a, x, y)
    ib, nb = repair(b, y, x)
    hits = {"i2t": owners[ia] == torch.arange(len(x), device=x.device)[:, None],
            "t2i": ib == owners[:, None]}
    return {f"{side}_R@{k}": match[:, :k].any(1).sum().item() / len(match)
            for side, match in hits.items() for k in KS}, (na, nb)


def reference(m, images, reduced, flat, owners, seed):
    return {**alignment_metrics(m, images, reduced, seed=seed, block_size=256),
            **retrieval_metrics(m, images, flat, owners, block_size=256)}


def text_data(raw):
    if raw.ndim != 3 or raw.shape[1:] != (5, 768):
        raise ValueError("E2-T3 requires [N,5,768] validation captions")
    pooled = reduce_embeddings(raw).float()
    flat = F.normalize(raw.float(), dim=-1).flatten(0, 1)
    ids = torch.arange(len(raw)).repeat_interleave(5)
    valid = torch.isfinite(flat).all(1)
    ids = ids[valid]
    if not torch.bincount(ids, minlength=len(raw)).all():
        raise ValueError("Missing valid captions for an image")
    return pooled, flat[valid], ids


@torch.inference_mode()
def evaluate(a, seed_id):
    ckpt = a.source / f"seed_{seed_id}/model.pt"
    manifest = read_manifest(a.manifest.resolve())
    rows, sha = validate_manifest_identity(a.manifest, manifest)
    model = ConsensusAlign.load(ckpt)
    seed = int(model.state["seed"])
    for key, size in (("vision", 12), ("text", 3)):
        if len(manifest[key]) != size or set(model.state[key]["order"]) != set(manifest[key]):
            raise ValueError(f"Checkpoint and manifest disagree on {key}")
    n = min(a.limit or len(rows), len(rows))
    if n < 2:
        raise ValueError("Need at least two validation images")
    images = {h: reduce_embeddings(read_tensor(spec["path"])[:n]).float()
              for h, spec in manifest["vision"].items()}
    out = a.out / f"seed_{seed_id}"
    start = time.perf_counter()
    results, errors, repairs = [], {}, [0, 0]
    for t, spec in manifest["text"].items():
        pooled, flat, owners = text_data(read_tensor(spec["path"])[:n])
        if a.mode != "reference":
            mu = model.state["text"]["means"][t].float().to(a.device)
            y = center(pooled.to(a.device), mu)
            caps = center(flat.to(a.device), mu)
            ids = owners.to(a.device)
        for h, feats in images.items():
            m = model.interface(h, t)
            if a.mode == "reference":
                metrics = reference(m, feats, pooled, flat, owners, seed)
            else:
                x = center(feats.to(a.device), m.mean_x.float().to(a.device))
                x = F.normalize(x @ m.weight.float().to(a.device), dim=-1)
                metrics = ranks(x, y, seed, a.bi)
                if a.mode == "exact":
                    metrics.update(sorted_retrieval(x, caps, ids, min(a.bi, 256)))
                else:
                    rec, counts = retrieve(x, caps, ids, a.bi, a.bt)
                    metrics.update(rec)
                    repairs = [p+q for p, q in zip(repairs, counts)]
            if a.verify:
                ref = reference(m, feats, pooled, flat, owners, seed)
                for k, value in ref.items():
                    errors[k] = max(errors.get(k, 0.), abs(value - metrics[k]))
            results.append(dict(vision=h, text=t, **metrics))
            print(f"[{len(results)}/36] {h} -> {t} FOSCTTM={metrics['foscttm']:.6f} "
                  f"I2T@1={metrics['i2t_R@1']:.6f} T2I@1={metrics['t2i_R@1']:.6f}", flush=True)
    passed = all(e <= {"foscttm": 1e-5, "mean_rank": .1}.get(k, 1e-4)
                 for k, e in errors.items())
    report = dict(task="paired_validation_alignment_and_retrieval", validation_only=True,
                  training_used_pairs=0, model=str(ckpt.resolve()), seed=seed,
                  num_validation_images=n, image_index_sha256=sha, results=results,
                  mode=a.mode, blocks=[a.bi, a.bt], tie_rows_i2t_t2i=repairs,
                  elapsed_seconds=time.perf_counter()-start)
    if a.verify:
        report.update(max_abs_delta=errors, passed=passed)
        print("Alignment max deltas", errors)
    dest = out / (f"alignment_smoke_{n}.json" if a.limit else "alignment.json")
    write_json(dest, report)
    print(dest)
    if not passed:
        raise RuntimeError("Alignment differs from CPU reference. Inspect max_abs_delta.")
