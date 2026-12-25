"""Open exported native interfaces without loading PCA or training features."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from consensusalign.data import seed_at
from ..common import read_json, sha256_file
from ..e2_t3.encoders import MODELS
from ..e2_v2_t3.protocol import V2, V3

# Method -> branch(es). Only the independent ensemble shares B0's v2 branch.
METHODS = dict(
    e2_t3=("v2",),
    hisd_max=("max",),
    hisd_min=("min",),
    independent_ensemble=("v2", "v3"),
    joint=("joint_v2", "joint_v3"),
)
RANKS = [f"rank{i:02d}" for i in range(5)]
HEADS = dict(v2=V2, v3=V3, joint=V2 + V3, max=RANKS, min=RANKS)
ROOT = Path("outputs/ah_consensusalign_multiview")
BASE = ROOT / "e2_t3"
DUAL = ROOT / "e2_v2_t3"
HISD = Path("outputs/ovss/e2_t3_hisd/instance_k5")


def dirs(a):
    seed = f"seed_{a.seed}"
    runs = dict(
        v2=a.base / seed,
        v3=a.dual / "v3" / seed,
        joint=a.dual / "joint" / seed,
        max=a.hisd / seed / "max" / seed,
        min=a.hisd / seed / "min" / seed,
    )
    return {k: v / "native_mappings" for k, v in runs.items()}


def needed(methods):
    return list(dict.fromkeys(b for m in methods for b in METHODS[m]))


def source(b):
    return "joint" if b.startswith("joint_") else b


def load_run(folder, key, seed_index, identity):
    run = read_json(folder.parent / "run.json")
    seed = seed_at(seed_index)
    heads, texts = run["vision_views"], run["text_views"]
    split = run["split"]
    if (
        run["status"] != "complete"
        or run["seed_index"] != seed_index
        or run["seed"] != seed
        or not run["strict_unpaired"]
        or run["anchors"]
        or run["num_pairs"]
        or split["intersection"]
        or split["seed"] != seed
        or split["num_pairs"]
        or run["weighting"] != "uniform"
        or run["latent_dim"] != 768
        or sorted(heads) != sorted(HEADS[key])
        or sorted(texts) != sorted(MODELS)
    ):
        raise ValueError(f"Unexpected training metadata for {key}: {folder.parent}/run.json")
    if key in ("min", "max"):
        selection = folder.parent.parent / "selection.json"
        if selection.exists():
            s = read_json(selection)
            if (s["scope"], s["mode"], s["seed_index"], s["views"]) != (
                "instance",
                key,
                seed_index,
                heads,
            ):
                raise ValueError(f"Wrong HISD selection: {selection}")
    if key in ("v3", "joint"):
        manifest = Path(run["manifest"])
        if not manifest.is_file():
            manifest = Path(f"configs/attention_consensus_e2_v2_t3/train/{key}.json")
        ident = read_json(manifest)["dinov3_identity"]
        if not {"source_commit", "checkpoint_sha256", "autocast"} <= ident.keys() or any(
            identity.get(k) != v for k, v in ident.items()
        ):
            raise ValueError(f"DINOv3 source/weights differ from {manifest}")
    index = read_json(folder / "index.json")["mappings"]
    expected = {(h, t) for h in heads for t in texts}
    if len(index) != len(expected) or {(r["vision"], r["text"]) for r in index} != expected:
        raise ValueError(f"Incomplete, duplicate or unexpected mapping in {folder}/index.json")
    maps, mx, my = {}, {}, {}
    digest = sha256()
    for h in heads:
        for t in texts:
            # Rebase stale absolute paths on this run (e.g. /mnt/sda vs /home).
            path = folder / f"{h}__{t}.pt"
            m = torch.load(path, map_location="cpu", weights_only=True)
            if (m["vision"], m["text"], m["seed"]) != (h, t, seed):
                raise ValueError(f"Wrong native interface: {path}")
            x, y, w = (m[k] for k in ("mean_x", "mean_y", "weight"))
            if (
                x.numel() != 768
                or y.numel() != 768
                or w.shape != (768, 768)
                or not all(v.is_floating_point() and torch.isfinite(v).all() for v in (x, y, w))
                or not torch.equal(mx.setdefault(h, x), x)
                or not torch.equal(my.setdefault(t, y), y)
            ):
                raise ValueError(f"Invalid tensors or inconsistent training means: {path}")
            maps[h, t] = SimpleNamespace(mean_x=x.reshape(1, 768), mean_y=y.reshape(1, 768), weight=w)
            digest.update(sha256_file(path).encode())
    info = dict(
        directory=str(folder.resolve()),
        count=len(maps),
        sha256=digest.hexdigest(),
        seed=seed,
        index_sha256=run["image_index_sha256"],
        split=split,
        vision=heads,
        text=texts,
    )
    print(f"OK  {key}: {len(maps)} maps  {folder}")
    return maps, info


def load(a, identity):
    models, meta, banks = {}, {}, {}
    paths = dirs(a)
    split_id = None
    for b in needed(a.methods):
        key = source(b)
        if key not in meta:
            maps, info = load_run(paths[key], key, a.seed, identity)
            banks[key] = maps
            meta[key] = info
            current = (
                info["index_sha256"],
                *(info["split"][s + "_image_ids_sha256"] for s in ("vision", "text")),
            )
            if not all(current) or (split_id and current != split_id):
                raise ValueError(f"Different COCO index or unpaired split in {key}")
            split_id = current
        names = V2 if b == "joint_v2" else V3 if b == "joint_v3" else meta[key]["vision"]
        state = dict(vision=dict(order=names), text=dict(order=meta[key]["text"]))
        models[b] = SimpleNamespace(state=state, interface=lambda h, t, bank=banks[key]: bank[h, t])
    return models, meta
