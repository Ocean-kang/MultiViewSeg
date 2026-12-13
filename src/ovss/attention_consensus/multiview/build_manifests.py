from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..common import read_index, read_json, sha256_file, write_json


def _check_feature(path: Path, image_ids: list[str], index_sha: str, expected_shape: tuple[int, int]):
    meta_path = Path(str(path) + ".meta.json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Missing feature tensor or metadata: {path}")
    meta = read_json(meta_path)
    if [str(x) for x in meta.get("image_ids", [])] != image_ids:
        raise ValueError(f"Image-ID order mismatch: {path}")
    if meta.get("image_index_sha256") not in (None, index_sha):
        raise ValueError(f"Image-index hash mismatch: {path}")
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Expected {path} shape {expected_shape}, got {getattr(tensor, 'shape', None)}")
    return meta


def _relative(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), base.resolve())


def build_one(count: int, image_index: Path, features_dir: Path, out_dir: Path, image_ids: list[str], index_sha: str):
    vision = {}
    for h in range(12):
        name = f"dinov2_b_head{h:02d}"
        path = features_dir / f"head{h:02d}.pt"
        _check_feature(path, image_ids, index_sha, (len(image_ids), 768))
        vision[name] = {"path": _relative(path, out_dir)}

    text = {}
    caption_meta = []
    for j in range(count):
        name = f"mpnet_caption{j:02d}"
        path = features_dir / f"caption_view{j:02d}.pt"
        meta = _check_feature(path, image_ids, index_sha, (len(image_ids), 768))
        if meta.get("view_index") != j:
            raise ValueError(f"Caption-view metadata index mismatch for {path}: expected {j}")
        caption_meta.append(meta)
        text[name] = {"path": _relative(path, out_dir)}

    seeds = {int(meta["caption_order_seed"]) for meta in caption_meta}
    permutations = {meta["caption_permutation_sha256"] for meta in caption_meta}
    if len(seeds) != 1 or len(permutations) != 1:
        raise ValueError("Caption views were not generated from the same deterministic per-image permutation")

    manifest = {
        "layout": "paired-corpus",
        "task": "alignment",
        "experiment": f"e2_c{count}",
        "row_index": _relative(image_index, out_dir),
        "image_index_sha256": index_sha,
        "vision": vision,
        "text": text,
        "protocol": {
            "strict_unpaired": True,
            "num_pairs": 0,
            "vision_views": 12,
            "text_views": count,
            "caption_order_seed": next(iter(seeds)),
            "caption_permutation_sha256": next(iter(permutations)),
            "text_reduction": "none; each manifest text key points to one [N,768] caption-view tensor",
            "split": "delegated unchanged to consensusalign.data.fitting_data; one shared text index for all caption views",
        },
    }
    output = out_dir / f"e2_c{count}.json"
    write_json(output, manifest)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build E2-C2/C3/C5 manifests from existing E2 heads and split caption views.")
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--features-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None, help="Optional experiment JSON; supplies text_views")
    parser.add_argument("--counts", default=None, help="Comma-separated caption view counts; overrides config")
    args = parser.parse_args(argv)

    config = read_json(args.config) if args.config else {}
    counts_value = args.counts if args.counts is not None else ",".join(str(x) for x in config.get("text_views", [2, 3, 5]))
    counts = [int(x) for x in counts_value.split(",") if x.strip()]
    if not counts or any(x not in (2, 3, 5) for x in counts) or len(set(counts)) != len(counts):
        raise ValueError("counts must be a unique subset of 2,3,5")
    index = read_index(args.image_index)
    image_ids = index["image_ids"]
    index_sha = sha256_file(args.image_index)
    features_dir, out_dir = args.features_dir.resolve(), args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for count in counts:
        path = build_one(count, args.image_index.resolve(), features_dir, out_dir, image_ids, index_sha)
        print(f"Created {path}")


if __name__ == "__main__":
    main()
