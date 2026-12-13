from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign, linear_cka
from consensusalign.data import load_features, read_manifest

from ..common import validate_manifest_identity, write_json


def _pairwise_cka(features: dict[str, torch.Tensor]):
    names = list(features)
    values = {}
    for a, b in itertools.combinations(names, 2):
        values[f"{a}__{b}"] = float(linear_cka(features[a], features[b]))
    mean = sum(values.values()) / len(values) if values else 1.0
    return values, mean, 1.0 - mean


def _factor_similarity(pool: dict):
    names = list(pool["order"])
    values = {}
    for a, b in itertools.combinations(names, 2):
        fa = pool["factors"][a].flatten()
        fb = pool["factors"][b].flatten()
        values[f"{a}__{b}"] = float(F.cosine_similarity(fa, fb, dim=0))
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze visual/text CKA and all native mapping geometries for E2-C2/C3/C5.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-rows", type=int, default=8000)
    args = parser.parse_args(argv)

    manifest = read_manifest(args.manifest.resolve())
    rows, index_sha = validate_manifest_identity(args.manifest, manifest)
    model = ConsensusAlign.load(args.model)
    train_rows = model.state.get("rows")
    if not train_rows or "vision" not in train_rows or "text" not in train_rows:
        raise ValueError("Checkpoint does not contain the original unpaired fitting row indices")
    vrows = torch.as_tensor(train_rows["vision"], dtype=torch.long)
    trows = torch.as_tensor(train_rows["text"], dtype=torch.long)
    if len(vrows) > args.max_rows:
        vrows = vrows[torch.linspace(0, len(vrows) - 1, args.max_rows).long()]
    if len(trows) > args.max_rows:
        trows = trows[torch.linspace(0, len(trows) - 1, args.max_rows).long()]

    visual = {
        name: load_features(manifest["vision"][name])[vrows]
        for name in model.state["vision"]["order"]
    }
    text = {
        name: load_features(manifest["text"][name])[trows]
        for name in model.state["text"]["order"]
    }
    visual_cka, visual_mean, visual_diversity = _pairwise_cka(visual)
    text_cka, text_mean, text_diversity = _pairwise_cka(text)

    vision_names = list(model.state["vision"]["order"])
    text_names = list(model.state["text"]["order"])
    mapping_labels, mapping_weights = [], []
    for vision_name in vision_names:
        for text_name in text_names:
            interface = model.interface(vision_name, text_name)
            mapping_labels.append(f"{vision_name}__{text_name}")
            mapping_weights.append(interface.weight.flatten().float())
    weight_matrix = F.normalize(torch.stack(mapping_weights), dim=1)
    similarity = weight_matrix @ weight_matrix.T
    same_visual, same_text, all_pairs = [], [], []
    for i in range(len(mapping_labels)):
        for j in range(i + 1, len(mapping_labels)):
            value = float(similarity[i, j])
            all_pairs.append(value)
            vi, ti = mapping_labels[i].split("__", 1)
            vj, tj = mapping_labels[j].split("__", 1)
            if vi == vj:
                same_visual.append(value)
            if ti == tj:
                same_text.append(value)

    output = {
        "experiment": manifest.get("experiment"),
        "model": str(args.model.resolve()),
        "seed": int(model.state["seed"]),
        "image_index_sha256": index_sha,
        "num_visual_views": len(vision_names),
        "num_text_views": len(text_names),
        "num_native_mappings": len(mapping_labels),
        "visual_view_pairwise_linear_cka": visual_cka,
        "visual_mean_pairwise_cka": visual_mean,
        "visual_diversity_1_minus_mean_cka": visual_diversity,
        "text_view_pairwise_linear_cka": text_cka,
        "text_mean_pairwise_cka": text_mean,
        "text_diversity_1_minus_mean_cka": text_diversity,
        "visual_native_factor_pairwise_cosine": _factor_similarity(model.state["vision"]),
        "text_native_factor_pairwise_cosine": _factor_similarity(model.state["text"]),
        "native_mapping_labels": mapping_labels,
        "native_mapping_weight_cosine_matrix": similarity.tolist(),
        "native_mapping_similarity_summary": {
            "all_distinct_mapping_pairs_mean_cosine": sum(all_pairs) / len(all_pairs) if all_pairs else 1.0,
            "same_visual_view_different_text_view_mean_cosine": sum(same_visual) / len(same_visual) if same_visual else None,
            "same_text_view_different_visual_view_mean_cosine": sum(same_text) / len(same_text) if same_text else None,
        },
        "analysis_rows": {"vision": len(vrows), "text": len(trows)},
        "note": "Native mapping similarity compares flattened W_hj matrices only; it does not include the mapping-specific centering statistics.",
    }
    write_json(args.out, output)
    print(
        f"Visual CKA={visual_mean:.4f} (diversity={visual_diversity:.4f}); "
        f"Text CKA={text_mean:.4f} (diversity={text_diversity:.4f}); "
        f"native maps={len(mapping_labels)}"
    )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
