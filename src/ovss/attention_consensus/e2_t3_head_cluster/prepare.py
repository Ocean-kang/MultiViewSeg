"""Offline cache generation. No changes to existing training code."""
import argparse
import json
from pathlib import Path
import numpy as np
from head_cluster import GLOBAL, INSTANCE, K, fit, transform


def load(path, key):
    if path.suffix == ".npy":
        if key:
            raise ValueError("--key applies to PyTorch dictionaries only")
        return np.load(path, mmap_mode="r", allow_pickle=False)
    if path.suffix not in (".pt", ".pth"):
        raise ValueError("Expected .npy, .pt or .pth")
    import torch
    x = torch.load(path, map_location="cpu", weights_only=True)
    if key:
        x = x[key]
    if not torch.is_tensor(x) or not x.is_floating_point():
        raise ValueError("Supply a float tensor or --key for its dictionary entry")
    return x


def ids(path):
    data = np.load(path, allow_pickle=False) if path.suffix == ".npy" else path.read_text().splitlines()
    if np.ndim(data) != 1:
        raise ValueError("Expected 1D list of COCO image IDs")
    values = [int(str(v).strip()) for v in data]
    if not values or len(set(values)) != len(values):
        raise ValueError("Empty or duplicate image IDs")
    return values


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads", required=True, type=Path, help="visual-only split in H00..H11 order")
    p.add_argument("--key", help="optional key in a .pt dictionary")
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--train-visual-only", action="store_true", help="fit on already split visual train set")
    group.add_argument("--plan", type=Path, help="apply an existing train plan, e.g. to validation")
    p.add_argument("--visual-ids", type=Path)
    p.add_argument("--text-ids", type=Path)
    p.add_argument("--seed", type=int, default=0, help="random grouping seed only")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--modes", nargs="+", choices=GLOBAL+INSTANCE, default=GLOBAL)
    a = p.parse_args()
    x = load(a.heads, a.key)
    if len(x.shape) != 3 or tuple(x.shape[1:]) != (12, 768) or len(x) == 0:
        p.error(f"Expected [N,12,768], got {x.shape}")
    if isinstance(x, np.ndarray) and x.dtype.kind != "f":
        p.error("Expected floating-point cache")
    if len(set(a.modes)) != len(a.modes):
        p.error("Duplicate modes")
    visual = ids(a.visual_ids) if a.visual_ids else None
    if visual is not None and len(visual) != len(x):
        p.error("Visual IDs do not match cache length")
    audit = {"source": str(a.heads.resolve()), "key": a.key, "shape": list(x.shape),
             "modes": a.modes, "fit": a.train_visual_only, "overlap": None}
    if a.text_ids:
        if visual is None or not a.train_visual_only:
            p.error("--text-ids requires --visual-ids and --train-visual-only")
        text = ids(a.text_ids)
        audit.update(n_text=len(text), overlap=len(set(visual).intersection(text)))
        if audit["overlap"]:
            p.error("Training split contains shared IDs")
    elif a.train_visual_only:
        print("WARNING: split overlap unverified. Check Step18's actual train IDs.")
    if a.train_visual_only and len(x) != 41391:
        print(f"WARNING: nonstandard train count {len(x)}. Step18 expects 41391 visual rows.")
    a.out.mkdir(parents=True, exist_ok=False)
    plan = fit(x, a.seed, a.batch) if a.train_visual_only else json.loads(a.plan.read_text())
    save(a.out/"plan.json", plan)
    save(a.out/"audit.json", audit)
    if visual is not None:
        np.save(a.out/"visual_ids.npy", np.array(visual, np.int64))
    print("reference medoids", plan["centers"], "labels", plan["labels"], flush=True)
    for mode in a.modes:
        temp = a.out / (mode + ".partial.npy")
        y = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(x), K, 768))
        stats = {}
        transform(x, plan, mode, a.batch, out=y, stats=stats)
        y.flush()
        del y
        temp.rename(a.out / (mode + ".npy"))
        save(a.out/(mode+".json"), stats)
        print(mode, "representation_error", stats["representation_error"], flush=True)
    (a.out/"DONE").touch()


if __name__ == "__main__":
    main()
