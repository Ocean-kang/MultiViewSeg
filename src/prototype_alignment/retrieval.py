"""Deterministic rank by descending score and ascending original class ID."""
import torch
from ._matrix import align


def prototype_retrieval(similarity, class_ids, *, text_ids=None, ks=(1, 5, 10), details=False):
    s, ids = align(similarity, class_ids, text_ids)
    ks = tuple(ks)
    if any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("Recall thresholds must be positive integers")
    ks = sorted({k for k in ks if k < len(ids)})
    stats, cols, recalls = {}, {}, []
    for p, x in (("v2t_", s), ("t2v_", s.T)):
        y = x.diagonal()[:, None]
        equal = x == y
        rank = 1 + (x > y).sum(1) + (equal & (ids[None, :] < ids[:, None])).sum(1)
        top = x == x.amax(1, keepdim=True)
        nearest = ids.expand_as(x).masked_fill(~top, torch.iinfo(torch.long).max).amin(1)
        ties, top_ties = equal.sum(1) - 1, top.sum(1) - 1
        stats[p+"retrieval_mean_rank"] = rank.double().mean().item()
        stats[p+"MRR"] = rank.double().reciprocal().mean().item()
        stats[p+"positive_ties"] = ties.sum().item()
        stats[p+"top_tied_queries"] = (top_ties > 0).sum().item()
        for k in ks:
            value = (rank <= k).double().mean().item()
            stats[p+f"R@{k}"] = value
            recalls.append(value)
        cols[p+"rank"], cols[p+"nearest_id"] = rank, nearest
        cols[p+"positive_ties"], cols[p+"top_ties"] = ties, top_ties
    stats["MRR"] = (stats["v2t_MRR"] + stats["t2v_MRR"]) / 2
    stats["mR"] = sum(recalls) / len(recalls) if recalls else None
    return (stats, cols) if details else stats
