"""Shared input contract. Larger scores mean closer matches."""
import torch


def ids_tensor(values, n):
    ids = torch.as_tensor(values, device="cpu")
    if (ids.shape != (n,) or ids.is_floating_point() or ids.is_complex() or
            ids.dtype == torch.bool or ids.unique().numel() != n):
        raise ValueError("Require a unique integer class ID for every row")
    return ids.long()


def align(similarity, class_ids, text_ids=None):
    s = torch.as_tensor(similarity, device="cpu")
    if (s.ndim != 2 or len(s) < 2 or len(s) != s.shape[1] or s.is_complex()
            or not torch.isfinite(s).all()):
        raise ValueError("Expected finite real square scores with C >= 2")
    ids = ids_tensor(class_ids, len(s))
    if text_ids is not None:
        col = {key: i for i, key in enumerate(ids_tensor(text_ids, len(s)).tolist())}
        if set(col) != set(ids.tolist()):
            raise ValueError("Mismatched class sets")
        s = s[:, [col[key] for key in ids.tolist()]]
    return s, ids
