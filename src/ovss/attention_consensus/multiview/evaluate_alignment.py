from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign
from consensusalign.data import load_features, read_manifest, read_tensor
from consensusalign.evaluation import alignment_metrics, retrieval_metrics

from ..common import validate_manifest_identity, write_json


def _mean(values):
    return float(statistics.mean(values)) if values else None


def _composite_retrieval(model, vision_name, text_names, images, text_views, block_size=256):
    """Retrieve across K caption galleries while using the matching native map per view."""
    n = len(images)
    k_views = len(text_names)
    if any(len(text_views[name]) != n for name in text_names):
        raise ValueError("Every caption view must have the same validation image rows")
    owners = torch.cat([torch.arange(n) for _ in text_names])
    counts_i = {k: 0 for k in (1, 5, 10)}
    counts_t = {k: 0 for k in (1, 5, 10)}

    # Image -> all captions. Each caption-view block is scored by its own native mapping.
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        score_blocks = []
        for text_name in text_names:
            interface = model.interface(vision_name, text_name)
            score_blocks.append(interface.similarity(images[start:stop], text_views[text_name]))
        scores = torch.cat(score_blocks, dim=1)
        ranked = scores.argsort(1, descending=True)[:, : min(10, scores.shape[1])]
        matched = owners[ranked] == torch.arange(start, stop)[:, None]
        for rank in counts_i:
            counts_i[rank] += matched[:, :rank].any(1).sum().item()

    # Text -> image. Each caption view is queried through its own native mapping.
    for text_name in text_names:
        interface = model.interface(vision_name, text_name)
        captions = text_views[text_name]
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            scores = interface.similarity(images, captions[start:stop]).T
            ranked = scores.argsort(1, descending=True)[:, : min(10, n)]
            matches = ranked == torch.arange(start, stop)[:, None]
            for rank in counts_t:
                counts_t[rank] += matches[:, :rank].any(1).sum().item()

    return {
        **{f"i2t_R@{k}": counts_i[k] / n for k in counts_i},
        **{f"t2i_R@{k}": counts_t[k] / (n * k_views) for k in counts_t},
        "retrieval_caption_views": k_views,
        "retrieval_caption_candidates": n * k_views,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate E2 and E2-C2/C3/C5 on paired validation data; training remains strictly unpaired."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest.resolve())
    rows, index_sha = validate_manifest_identity(args.manifest, manifest)
    model = ConsensusAlign.load(args.model)
    vision_names = list(model.state["vision"]["order"])
    text_names = list(model.state["text"]["order"])
    if vision_names != list(manifest["vision"]):
        raise ValueError("Model visual view order differs from the validation manifest")
    if text_names != list(manifest["text"]):
        raise ValueError("Model text view order differs from the validation manifest")

    images = {name: load_features(manifest["vision"][name]) for name in vision_names}
    raw_text = {name: read_tensor(manifest["text"][name]["path"]) for name in text_names}
    is_mean_caption_baseline = len(text_names) == 1 and raw_text[text_names[0]].ndim == 3
    per_mapping = []
    per_vision = []

    if is_mean_caption_baseline:
        text_name = text_names[0]
        raw = F.normalize(raw_text[text_name].float(), dim=-1)
        if raw.shape[1] != 5 or raw.shape[2] != 768:
            raise ValueError("E2 baseline expects [N,5,768] raw MPNet caption features")
        flat_captions = raw.reshape(-1, raw.shape[-1])
        owners = torch.arange(len(raw)).repeat_interleave(raw.shape[1])
        reduced = load_features(manifest["text"][text_name])
        for vision_name in vision_names:
            interface = model.interface(vision_name, text_name)
            aligned = alignment_metrics(
                interface, images[vision_name], reduced,
                seed=int(model.state["seed"]), block_size=args.block_size,
            )
            retrieval = retrieval_metrics(
                interface, images[vision_name], flat_captions, owners, block_size=args.block_size
            )
            per_mapping.append({"vision": vision_name, "text": text_name, **aligned})
            per_vision.append({"vision": vision_name, **aligned, **retrieval})
        alignment_protocol = "FOSCTTM/MeanRank use the mean of five normalized captions; retrieval uses all five raw caption vectors."
        retrieval_caption_views = 5
    else:
        if any(raw_text[name].ndim != 2 for name in text_names):
            raise ValueError("E2-C2/C3/C5 manifests must contain separate [N,768] caption-view files")
        text_views = {name: load_features(manifest["text"][name]) for name in text_names}
        for vision_name in vision_names:
            view_alignment = []
            for text_name in text_names:
                aligned = alignment_metrics(
                    model.interface(vision_name, text_name),
                    images[vision_name],
                    text_views[text_name],
                    seed=int(model.state["seed"]),
                    block_size=args.block_size,
                )
                per_mapping.append({"vision": vision_name, "text": text_name, **aligned})
                view_alignment.append(aligned)
            retrieval = _composite_retrieval(
                model, vision_name, text_names, images[vision_name], text_views, args.block_size
            )
            per_vision.append(
                {
                    "vision": vision_name,
                    "foscttm": _mean([x["foscttm"] for x in view_alignment]),
                    "mean_rank": _mean([x["mean_rank"] for x in view_alignment]),
                    **retrieval,
                }
            )
        alignment_protocol = "FOSCTTM/MeanRank are computed per native caption view and averaged; retrieval concatenates all selected caption-view galleries and uses the corresponding native map for each gallery."
        retrieval_caption_views = len(text_names)

    summary = {
        "foscttm": _mean([x["foscttm"] for x in per_mapping]),
        "mean_rank": _mean([x["mean_rank"] for x in per_mapping]),
        **{
            metric: _mean([x[metric] for x in per_vision])
            for metric in ("i2t_R@1", "i2t_R@5", "i2t_R@10", "t2i_R@1", "t2i_R@5", "t2i_R@10")
        },
    }
    output = {
        "task": "paired_validation_alignment_and_retrieval",
        "validation_only": True,
        "training_used_pairs": 0,
        "strict_unpaired_training": True,
        "experiment": manifest.get("experiment"),
        "model": str(args.model.resolve()),
        "manifest": str(args.manifest.resolve()),
        "seed": int(model.state["seed"]),
        "num_validation_images": len(rows),
        "image_index_sha256": index_sha,
        "vision_views": vision_names,
        "text_views": text_names,
        "num_native_mappings": len(vision_names) * len(text_names),
        "retrieval_caption_views": retrieval_caption_views,
        "alignment_protocol": alignment_protocol,
        "summary": summary,
        "per_vision_view": per_vision,
        "per_native_mapping_alignment": per_mapping,
    }
    write_json(args.out, output)
    print(
        f"{manifest.get('experiment')}: FOSCTTM={summary['foscttm']:.5f}, "
        f"MeanRank={summary['mean_rank']:.1f}, I2T R@1={summary['i2t_R@1']:.4f}, "
        f"T2I R@1={summary['t2i_R@1']:.4f}; maps={len(vision_names) * len(text_names)}"
    )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
