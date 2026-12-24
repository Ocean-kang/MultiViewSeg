"""Mapping-independent scoring interface and the optional E2-T3 Fast adapter."""
import csv
from pathlib import Path
import statistics

import torch

from ._matrix import align
from .foscttm import prototype_foscttm
from .retrieval import prototype_retrieval
from .mnn import mnn_accuracy


@torch.inference_mode()
def evaluate_similarity(similarity, class_ids, *, text_ids=None, ks=(1, 5, 10)):
    """Return (summary, rows) in visual input order. Exact equality defines ties."""
    s, ids = align(similarity, class_ids, text_ids)
    summary, cols = {}, {"class_id": ids, "positive_similarity": s.diagonal()}
    for metric in (prototype_foscttm, prototype_retrieval, mnn_accuracy):
        kwargs = {"ks": ks} if metric is prototype_retrieval else {}
        values, fields = metric(s, ids, details=True, **kwargs)
        summary.update(values)
        cols.update(fields)
    rows = [dict(zip(cols, row)) for row in zip(*(v.tolist() for v in cols.values()))]
    return summary, rows


class FastMapping:
    """Read-only E2-T3 checkpoint adapter. No fit or calibration."""
    def __init__(self, checkpoint):
        from consensusalign.core import ConsensusAlign
        from .prototypes import TEXT, digest
        self.path = Path(checkpoint).expanduser()
        if self.path.is_dir() and (self.path/"native_mappings").is_dir():
            self.path = self.path/"native_mappings"
        if self.path.is_dir() and (self.path/"model.pt").is_file():
            self.path = self.path/"model.pt"
        if self.path.is_dir():
            from ._native import NativeCollection
            self.model = NativeCollection(self.path)
            sha = self.model.sha256
        else:
            self.model = ConsensusAlign.load(self.path)
            sha = digest(self.path)
        v, t = (self.model.state[m]["order"] for m in ("vision", "text"))
        if (len(v) != 12 or len(set(v)) != 12 or len(t) != 3 or set(t) != set(TEXT)
                or self.model.interface(v[0], t[0]).weight.shape != (768, 768)):
            raise ValueError(f"Expected E2-T3 12x3 768-D model.pt: {self.path}. Use mapping(V,T) for other models.")
        self.info = dict(checkpoint=str(self.path.resolve()), checkpoint_sha256=sha,
                         training_seed=self.model.state.get("seed"), vision_heads=list(v),
                         text_encoders=list(t), native_maps=36, fusion="equal_mean_of_36_native_scores")

    @torch.inference_mode()
    def __call__(self, visual, text):
        from ovss.attention_consensus.e2_t3_fast.scorer import Scorer
        sc = Scorer(self.model, text, visual.device, mode="fast")
        s = sc.score(visual[None], verify=True)[0]
        self.info.update(mode=sc.mode, orthogonality_error=sc.orth, max_reference_error=sc.error)
        return s


def write_csv(path, rows):
    from .prototypes import output_path
    output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_prototypes(benchmark, mapping, *, visual_encoder="dinov2_vitb14_reg_448",
                        text_encoders=("mpnet", "clip_vitl14", "distilroberta"), device="cpu",
                        cache_root="outputs/prototypes", output_dir=None, limit=0, class_ids=None,
                        seed_index=None):
    """Call mapping(V, T) once. No labels, IDs or masks are passed to the mapping."""
    from .prototypes import load_prototypes, output_path, save
    v, t, meta = load_prototypes(benchmark, visual_encoder, text_encoders, cache_root=cache_root,
                                 limit=limit, device=device, class_ids=class_ids)
    ids, names = meta["class_ids"], meta["classes"]
    s = torch.as_tensor(mapping(v, t)).detach().cpu()
    if s.dtype == torch.bfloat16:
        s = s.float()
    summary, rows = evaluate_similarity(s, ids)
    for row in rows:
        i = row["class_id"]
        row.update(class_name=names[i], v2t_nearest_class=names[row["v2t_nearest_id"]],
                   t2v_nearest_class=names[row["t2v_nearest_id"]])
        for key in ("num_images", "mask_area", "patch_weight", "invalid_regions"):
            row[key] = meta[key][i]
    report = dict(seed_index=seed_index, **meta, **summary,
                  mapping=dict(mapping.info) if isinstance(mapping, FastMapping) else {"mode":"custom"})
    if output_dir is not None:
        import numpy as np
        folder = output_path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder/"prototype_similarity.npy", s.numpy(), allow_pickle=False)
        write_csv(folder/"prototype_per_class.csv", rows)
        save(folder/"prototype_alignment.json", report)
    return dict(metrics=summary, per_class=rows, similarity=s, report=report)


def summarize(path, reports):
    """Summarize only the current invocation, with sample SD for n >= 2."""
    groups, rows = {}, []
    for report in reports:
        ds, seed = report["benchmark"], report["seed_index"]
        values = {k:v for k,v in report.items() if k.startswith(("v2t_", "t2v_")) or
                  k in ("num_classes", "proto_foscttm", "MRR", "mR", "mnn_acc", "num_mutual_correct")}
        protocol = (report["class_ids"], report["visual_sha256"], report["text_sha256"])
        ref, batch = groups.setdefault(ds, (protocol, []))
        if ref != protocol:
            raise ValueError(f"Different class IDs or caches across seeds for {ds}")
        batch.append(values)
        rows.append(dict(benchmark=ds, seed=seed, n_seeds=1, **values))
    for ds, (_, batch) in groups.items():
        for label, fn in (("mean", statistics.mean), ("std", statistics.stdev)):
            if label == "std" and len(batch) == 1:
                continue
            rows.append(dict(benchmark=ds, seed=label, n_seeds=len(batch),
                             **{k:fn([b[k] for b in batch]) for k in batch[0]}))
    write_csv(path, rows)
