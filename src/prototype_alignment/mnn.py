"""Only a strictly unique true nearest neighbor in BOTH directions counts."""
from ._matrix import align


def mnn_accuracy(similarity, class_ids, *, text_ids=None, details=False):
    s, ids = align(similarity, class_ids, text_ids)
    positive = s.diagonal()
    mutual = ((s >= positive[:, None]).sum(1) == 1) & ((s >= positive[None, :]).sum(0) == 1)
    stats = dict(mnn_acc=mutual.double().mean().item(), num_mutual_correct=int(mutual.sum()),
                 num_classes=len(ids))
    return (stats, {"mutual_correct": mutual}) if details else stats
