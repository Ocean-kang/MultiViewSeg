"""Midrank FOSCTTM with half credit for equal non-diagonal scores."""
from ._matrix import align


def prototype_foscttm(similarity, class_ids, *, text_ids=None, details=False):
    s, ids = align(similarity, class_ids, text_ids)
    stats, cols = {}, {}
    for p, x in (("v2t", s), ("t2v", s.T)):
        y = x.diagonal()[:, None]
        rank = 1 + (x > y).sum(1).double() + 0.5 * ((x == y).sum(1) - 1)
        fos = (rank - 1) / (len(ids) - 1)
        stats[p+"_mean_rank"] = rank.mean().item()
        stats[p+"_foscttm"] = fos.mean().item()
        cols[p+"_midrank"], cols[p+"_foscttm"] = rank, fos
    stats["proto_foscttm"] = (stats["v2t_foscttm"] + stats["t2v_foscttm"]) / 2
    return (stats, cols) if details else stats
