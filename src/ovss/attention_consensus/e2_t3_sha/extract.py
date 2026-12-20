from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from ovss.dino_backend import get_last_attention_module

from ..common import atomic_torch_save, read_index, read_json, sha256_file, write_json


class IndexedImages(Dataset):
    def __init__(self, rows, image_root: Path, image_size: int):
        self.rows = rows
        self.image_root = image_root
        self.transform = T.Compose(
            [
                T.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["file_name"])
        if not path.is_absolute():
            path = self.image_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Missing COCO image {path} for image_id={row['image_id']}")
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), index


from .views import encode_views

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract DINOv2-B/14-Reg CLS and 12 SHA patch-head features."
    )
    parser.add_argument("--image-index", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--hub-repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14_reg")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    index = read_index(args.image_index)
    rows, image_ids = index["images"], index["image_ids"]
    if args.image_size != 448:
        raise ValueError("The first AH-ConsensusAlign protocol fixes input resolution at 448")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out_dir / ".shards"
    if args.overwrite:
        import shutil
        shutil.rmtree(shard_dir, ignore_errors=True)
        for path in list(args.out_dir.glob("*.pt")) + list(args.out_dir.glob("*.pt.meta.json")):
            path.unlink(missing_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "image_index_sha256": sha256_file(args.image_index),
        "model_name": args.model_name,
        "hub_repo": args.hub_repo,
        "image_size": args.image_size,
        "feature_type": "L2-normalized SHA v1 CLS attention times patch KK softmax weighted sum of x_norm_patchtokens",
        "global_feature_type": "mean(x_norm_patchtokens), same pooling as existing ovss.extract_dino448.py",
        "auxiliary_global_feature_type": "x_norm_clstoken (CLS-only)",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    expected_heads = 12
    final_names = ["global_mean_patch.pt", "global_cls.pt"] + [
        f"head{i:02d}.pt" for i in range(expected_heads)
    ]
    if all((args.out_dir / name).is_file() and Path(str(args.out_dir / name) + ".meta.json").is_file() for name in final_names):
        metas = [read_json(str(args.out_dir / name) + ".meta.json") for name in final_names]
        if all(m.get("config_hash") == config_hash and m.get("image_ids") == image_ids for m in metas):
            print("Verified complete DINO feature cache; nothing to do.")
            return

    print(f"Loading {args.model_name} from torch.hub ({args.hub_repo})")
    model = torch.hub.load(args.hub_repo, args.model_name, pretrained=True).eval().to(device)
    attention_module = get_last_attention_module(model)
    dataset = IndexedImages(rows, args.image_root, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=args.workers > 0,
    )

    shard_paths = []
    for batch_no, (images, indices) in enumerate(tqdm(loader, desc="DINOv2 attention views")):
        start = int(indices.min().item())
        stop = int(indices.max().item()) + 1
        if not torch.equal(indices, torch.arange(start, stop)):
            raise RuntimeError("DataLoader changed image-index order")
        shard = shard_dir / f"{start:09d}_{stop:09d}.pt"
        shard_paths.append(shard)
        if shard.is_file():
            cached = torch.load(shard, map_location="cpu", weights_only=True)
            if cached.get("config_hash") != config_hash or cached.get("start") != start or cached.get("stop") != stop:
                raise ValueError(f"Stale or incompatible feature shard: {shard}")
            continue
        features = encode_views(model, attention_module, images, device)
        if features.shape != (stop - start, expected_heads + 2, 768):
            raise RuntimeError(f"Unexpected extracted feature shape: {tuple(features.shape)}")
        atomic_torch_save(
            {"start": start, "stop": stop, "config_hash": config_hash, "features": features},
            shard,
        )

    # Materialize one view at a time to keep host-memory use bounded.
    for view_index, name in enumerate(final_names):
        pieces = []
        for shard in shard_paths:
            cached = torch.load(shard, map_location="cpu", weights_only=True)
            pieces.append(cached["features"][:, view_index, :])
        output = torch.cat(pieces, dim=0).contiguous()
        if output.shape != (len(rows), 768):
            raise RuntimeError(f"Final {name} has an invalid shape {tuple(output.shape)}")
        out_path = args.out_dir / name
        atomic_torch_save(output, out_path)
        meta = {
            **config,
            "config_hash": config_hash,
            "view": (
                "global_mean_patch"
                if view_index == 0
                else "global_cls"
                if view_index == 1
                else f"attention_head_{view_index - 2:02d}"
            ),
            "feature_type": (
                "mean(x_norm_patchtokens)"
                if view_index == 0
                else "x_norm_clstoken (CLS-only)"
                if view_index == 1
                else "L2-normalized SHA v1 CLS attention times patch KK softmax weighted sum of x_norm_patchtokens"
            ),
            "feature_shape": list(output.shape),
            "dtype": str(output.dtype),
            "num_images": len(rows),
            "num_heads": expected_heads,
            "patch_tokens": 1024,
            "patch_grid": [32, 32],
            "prefix_tokens_excluded_from_attention": True,
            "image_ids": image_ids,
            "image_index": str(args.image_index.resolve()),
            "row_order": "exact order of image_index",
        }
        write_json(str(out_path) + ".meta.json", meta)
        print(f"Saved {out_path}: {tuple(output.shape)}")

    # Shards are retained until every final tensor and sidecar has been written.
    import shutil
    shutil.rmtree(shard_dir)
    print("DINO extraction complete: global CLS + 12 independent attention-head views.")


if __name__ == "__main__":
    main()
