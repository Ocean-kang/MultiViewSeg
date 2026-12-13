from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ..common import atomic_torch_save, read_index, read_json, sha256_file, write_json


def make_caption_permutation(num_images: int, seed: int) -> torch.Tensor:
    """Return a deterministic [N,5] per-image permutation of caption slots."""
    if num_images < 1:
        raise ValueError("num_images must be positive")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.stack([torch.randperm(5, generator=generator) for _ in range(num_images)])


def split_caption_views(features: torch.Tensor, permutation: torch.Tensor) -> list[torch.Tensor]:
    """Split [N,5,D] into five [N,D] views without averaging captions."""
    if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[1] != 5:
        raise ValueError(f"Expected [N,5,D] caption features, got {getattr(features, 'shape', None)}")
    n, _, dim = features.shape
    if permutation.shape != (n, 5):
        raise ValueError(f"Expected permutation shape {(n, 5)}, got {tuple(permutation.shape)}")
    if not torch.equal(torch.sort(permutation, dim=1).values, torch.arange(5).expand(n, -1)):
        raise ValueError("Every row of permutation must contain 0,1,2,3,4 exactly once")
    rows = torch.arange(n)
    normalized = F.normalize(features.float(), dim=-1)
    views = [normalized[rows, permutation[:, j]].to(torch.float16).contiguous() for j in range(5)]
    if any(view.shape != (n, dim) for view in views):
        raise RuntimeError("Caption view split produced an unexpected shape")
    return views


def _load_caption_tensor(path: Path) -> torch.Tensor:
    try:
        value = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except RuntimeError as exc:
        if "mmap can only be used with files saved with" not in str(exc):
            raise
        value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected a tensor in {path}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Create five independently stored MPNet caption views from the existing [N,5,768] cache."
    )
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--caption-features", required=True, type=Path,
                        help="Existing mpnet_captions.pt [N,5,768]; no MPNet re-encoding is performed")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None, help="Optional experiment JSON; supplies caption_order_seed")
    parser.add_argument("--seed", type=int, default=None,
                        help="Fixed per-image caption permutation seed, independent of the unpaired split seed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = read_json(args.config) if args.config else {}
    caption_seed = int(args.seed if args.seed is not None else config.get("caption_order_seed", 20261211))

    index = read_index(args.image_index)
    rows, image_ids = index["images"], index["image_ids"]
    index_sha = sha256_file(args.image_index)
    source = args.caption_features.resolve()
    source_meta_path = Path(str(source) + ".meta.json")
    if not source.is_file() or not source_meta_path.is_file():
        raise FileNotFoundError(f"Expected both {source} and {source_meta_path}")
    source_meta = read_json(source_meta_path)
    if [str(x) for x in source_meta.get("image_ids", [])] != image_ids:
        raise ValueError("MPNet feature image_ids do not match the authoritative image index")
    if source_meta.get("image_index_sha256") not in (None, index_sha):
        raise ValueError("MPNet feature image-index SHA256 does not match the authoritative index")
    if any(len(row.get("caption_ids", [])) != 5 for row in rows):
        raise ValueError("Every indexed image must contain exactly five original COCO caption IDs")
    expected_caption_ids = [[int(x) for x in row["caption_ids"]] for row in rows]
    if source_meta.get("caption_ids") is None:
        raise ValueError("MPNet metadata is missing caption_ids; refusing to guess caption-to-view identity")
    actual_caption_ids = [[int(x) for x in group] for group in source_meta["caption_ids"]]
    if actual_caption_ids != expected_caption_ids:
        raise ValueError("MPNet caption ID/order metadata does not match the image index")

    features = _load_caption_tensor(source)
    if features.shape != (len(rows), 5, 768):
        raise ValueError(f"Expected MPNet tensor [{len(rows)},5,768], got {tuple(features.shape)}")
    if not torch.isfinite(features.float()).all():
        raise ValueError("MPNet caption tensor contains non-finite values")

    permutation = make_caption_permutation(len(rows), caption_seed)
    views = split_caption_views(features, permutation)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    permutation_path = args.out_dir / f"caption_permutation_seed{caption_seed}.json"
    permutation_record = {
        "seed": caption_seed,
        "image_index_sha256": index_sha,
        "image_ids": image_ids,
        "caption_slot_permutation_per_image": permutation.tolist(),
        "caption_ids_per_view": [
            [expected_caption_ids[i][int(permutation[i, j])] for i in range(len(rows))]
            for j in range(5)
        ],
    }
    write_json(permutation_path, permutation_record)
    permutation_sha = hashlib.sha256(
        json.dumps(permutation_record["caption_slot_permutation_per_image"], separators=(",", ":")).encode()
    ).hexdigest()

    config = {
        "image_index_sha256": index_sha,
        "source_feature": source.name,
        "source_feature_sha256": sha256_file(source),
        "source_feature_config_hash": source_meta.get("config_hash"),
        "caption_order_seed": caption_seed,
        "caption_permutation_sha256": permutation_sha,
        "feature_shape": [len(rows), 768],
        "feature_type": "one independently encoded raw COCO caption per image; no caption averaging",
        "normalization": "L2 normalize each caption embedding independently",
        "row_order": "exact order of image_index",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    for j, view in enumerate(views):
        output = args.out_dir / f"caption_view{j:02d}.pt"
        meta_path = Path(str(output) + ".meta.json")
        if output.is_file() and meta_path.is_file() and not args.overwrite:
            old = read_json(meta_path)
            if (old.get("config_hash") == config_hash and old.get("image_ids") == image_ids
                    and old.get("view_index") == j
                    and old.get("selected_caption_ids") == permutation_record["caption_ids_per_view"][j]):
                print(f"Verified existing caption view: {output}")
                continue
            raise FileExistsError(f"Incompatible existing output {output}; pass --overwrite or choose another directory")
        atomic_torch_save(view, output)
        write_json(
            meta_path,
            {
                **config,
                "config_hash": config_hash,
                "view": f"caption_view{j:02d}",
                "view_index": j,
                "selected_caption_ids": permutation_record["caption_ids_per_view"][j],
                "image_ids": image_ids,
                "num_images": len(rows),
                "dtype": str(view.dtype),
                "permutation_file": str(permutation_path.resolve()),
            },
        )
        print(f"Saved {output}: {tuple(view.shape)}")

    write_json(
        args.out_dir / "caption_views_manifest.json",
        {
            "source": source.name,
            "source_shape": list(features.shape),
            "num_views": 5,
            "view_files": [f"caption_view{j:02d}.pt" for j in range(5)],
            "caption_order_seed": caption_seed,
            "caption_permutation_sha256": permutation_sha,
            "image_index_sha256": index_sha,
            "image_ids": image_ids,
            "permutation_file": str(permutation_path.resolve()),
            "note": "Each view contains exactly one raw caption embedding per image. Views are not averaged.",
        },
    )


if __name__ == "__main__":
    main()
