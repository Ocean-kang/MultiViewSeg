from __future__ import annotations

import argparse
from pathlib import Path

import torch

from consensusalign.data import fitting_data, read_manifest, seed_at

from ..common import make_unpaired_split, validate_manifest_identity, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate E2-C2/C3/C5 strict-unpaired row identities and split semantics.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--seed-index", type=int, default=0, choices=range(5))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest.resolve())
    rows, index_sha = validate_manifest_identity(args.manifest, manifest)
    if len(manifest["vision"]) != 12:
        raise ValueError(f"Expected 12 visual views, found {len(manifest['vision'])}")
    if len(manifest["text"]) not in (2, 3, 5):
        raise ValueError(f"Expected 2, 3 or 5 independent text views, found {len(manifest['text'])}")
    seed = seed_at(args.seed_index)
    ids = [str(row["image_id"]) for row in rows]
    expected_v, expected_t, split_report = make_unpaired_split(ids, seed)
    data, actual_rows, anchors = fitting_data(manifest, seed, num_pairs=0)
    if anchors is not None:
        raise RuntimeError("fitting_data returned anchors even though num_pairs=0")
    if not torch.equal(expected_v, actual_rows["vision"]) or not torch.equal(expected_t, actual_rows["text"]):
        raise RuntimeError("The custom identity check differs from original fitting_data() split")
    if set(actual_rows["vision"].tolist()).intersection(actual_rows["text"].tolist()):
        raise RuntimeError("Vision and text row indices overlap")
    if any(x.ndim != 2 or x.shape[1] != 768 for x in data["vision"].values()):
        raise ValueError("Every visual feature view must load as [N/2,768]")
    if any(x.ndim != 2 or x.shape[1] != 768 for x in data["text"].values()):
        raise ValueError("Every text feature view must load as [N/2,768]; 3D caption tensors are forbidden")
    if len({tuple(x.shape) for x in data["vision"].values()}) != 1:
        raise ValueError("Visual views do not share the same split rows")
    if len({tuple(x.shape) for x in data["text"].values()}) != 1:
        raise ValueError("Text views do not share the same split rows")

    report = {
        "status": "PASS",
        "experiment": manifest.get("experiment"),
        "manifest": str(args.manifest.resolve()),
        "image_index_sha256": index_sha,
        "seed_index": args.seed_index,
        "seed": seed,
        "num_pairs": 0,
        "anchors": None,
        "strict_unpaired": True,
        "vision_views": list(manifest["vision"]),
        "text_views": list(manifest["text"]),
        "vision_loaded_shape": list(next(iter(data["vision"].values())).shape),
        "text_loaded_shape": list(next(iter(data["text"].values())).shape),
        "split": split_report,
        "checks": {
            "all_feature_sidecars_match_image_index": True,
            "all_visual_views_share_vision_rows": True,
            "all_caption_views_share_text_rows": True,
            "vision_text_image_ids_disjoint": True,
            "original_fitting_data_split_reproduced": True,
            "anchors_none": True,
            "no_caption_mean_reduction": True,
        },
    }
    write_json(args.out, report)
    print(
        f"PASS | N={len(rows)} | vision={len(expected_v)} | text={len(expected_t)} | "
        f"intersection=0 | num_pairs=0 | anchors=None | seed={seed}"
    )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
