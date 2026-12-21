"""An explicit boundary between Step18 split tensors and the five clustered views."""
import json
from pathlib import Path
if __package__:
    from .head_cluster import fit, transform
else:
    from head_cluster import fit, transform


def make_views(train_heads, val_heads, visual_ids, text_ids, mode, output_dir,
               seed=0, batch=128):
    """Pass 12-head tensors AFTER splitting, BEFORE Step18's HISD selection.
    Each ID is a COCO image ID. Text IDs refer to caption groups, one per group.
    Return tensors for the existing K=5 route, preserving original row order.
    """
    v, t = [int(i) for i in visual_ids], [int(i) for i in text_ids]
    if len(v) != len(train_heads) or len(v) != len(set(v)) or not v:
        raise ValueError("Supply one unique visual ID per training row")
    if not t or len(set(t)) != len(t) or set(v).intersection(t):
        raise ValueError("Expect unique, disjoint training image and caption-group IDs")
    if tuple(train_heads.shape[1:]) != (12, 768):
        raise ValueError("Expected [N,12,768] before the Step18 selector")
    plan = fit(train_heads, seed, batch)
    stats = {}
    train5 = transform(train_heads, plan, mode, batch, stats=stats)
    val5 = None if val_heads is None else transform(val_heads, plan, mode, batch)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(mode=mode, n_text=len(t), overlap=0, plan=plan, train_metrics=stats)
    audit = directory/"step20.json"
    if audit.exists() and json.loads(audit.read_text()) != record:
        raise ValueError("Different Step20 run at this path. Use a separate output directory.")
    audit.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    return train5, val5
