"""Step29: compare exported mappings at a fixed seed. See README.md."""

import argparse
import csv
import hashlib
import os
import statistics
from pathlib import Path

import torch
from ovss.dino_backend import DINOv2Reg
from ..common import read_json, write_json, sha256_file
from ..e2_t3_fast import ovss as fast
from ..e2_v2_t3.dinov3_backend import DINOv3, source_identity
from .evaluate import evaluate
from .mappings import BASE, DUAL, HISD, METHODS, load, needed, source

DATASETS = "voc20 context59 coco_stuff171 ade150 cityscapes voc21 context60".split()
METRICS = "mIoU p2t_foscttm t2p_ranking_error within_image_p2t_foscttm".split()
COUNTS = (
    "valid_patches eligible_centers keep_fraction intra_patches image_class_pairs "
    "no_valid_images single_class_images"
).split()
FIELDS = ["dataset", "method", "seed_index", "num_images"] + METRICS + COUNTS
env = os.getenv


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["check", "smoke", "all", "summary"])
    p.add_argument("--seed", type=int, default=env("SEED_INDEX", "0"))
    p.add_argument("--methods", nargs="+", default=env("METHODS", " ".join(METHODS)).split())
    p.add_argument("--benchmarks", nargs="+", default=env("BENCHMARKS", " ".join(DATASETS[:4])).split())
    p.add_argument("--device", default=env("DEVICE", "cuda:0"))
    p.add_argument("--batch", type=int, default=env("CROP_BATCH_SIZE", "4"))
    p.add_argument("--chunk", type=int, default=env("CLASS_CHUNK", "30"))
    p.add_argument("--max-images", dest="limit", type=int, default=env("MAX_IMAGES", "0"))
    p.add_argument("--data", type=Path, default=env("DATA_ROOT", "data"))
    p.add_argument("--base", type=Path, default=env("BASE_OUT_ROOT", str(BASE)))
    p.add_argument("--dual", type=Path, default=env("DUAL_ROOT", str(DUAL)))
    p.add_argument("--hisd", type=Path, default=env("HISD_ROOT", str(HISD)))
    p.add_argument("--text", type=Path, default=env("CLASS_ROOT"))
    p.add_argument("--out", type=Path, default=env("STEP29_ROOT", "outputs/mapping_reeval"))
    p.add_argument("--redo", action="store_true", default=env("SKIP_EXISTING", "1") == "0")
    a = p.parse_args()
    for group, allowed in ((a.methods, METHODS), (a.benchmarks, DATASETS)):
        if not group or len(group) != len(set(group)) or set(group) - set(allowed):
            p.error(f"Invalid selection {group}, choose from {list(allowed)}")
    if a.seed not in range(5) or a.limit < 0 or min(a.batch, a.chunk) < 1:
        p.error("Invalid seed, limit, batch or chunk")
    if a.stage == "smoke" and not a.limit:
        a.limit = 32
    if Path("outputs").resolve() not in a.out.resolve().parents:
        p.error("STEP29_ROOT must be a subdirectory of outputs/")
    if any(
        a.out.resolve() == root.resolve() or root.resolve() in a.out.resolve().parents
        for root in (a.base, a.dual, a.hisd)
    ):
        p.error("Choose STEP29_ROOT outside the mapping sources")
    a.out = a.out / (f"smoke_{a.limit}" if a.limit else "full")
    a.text = a.text or a.base / "text"
    a.device = torch.device(a.device)
    return a


def prepare(a, ds):
    cfg_path = Path("src/ovss/configs") / (
        ds + (".json" if ds in ("voc20", "voc21") else ".local.json")
    )
    cfg = read_json(cfg_path)
    names = fast.resolve_classes(cfg, cfg_path)
    proto = fast.prototypes(a.text / ds, names)
    if not all(torch.isfinite(t).all() for t in proto.values()):
        raise ValueError(f"Invalid class features: {ds}")
    pairs = fast.files(a, cfg)
    digest = hashlib.sha256()
    for pair in pairs:
        for path in pair:
            stat = path.stat()
            digest.update(f"{path.absolute()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    info = dict(
        dataset=ds,
        num_images=len(pairs),
        classes=names,
        seed_index=a.seed,
        dataset_config=str(cfg_path),
        dataset_config_sha256=sha256_file(cfg_path),
        data_list_sha256=digest.hexdigest(),
        max_images=a.limit,
        text_sha256={k: sha256_file(a.text / ds / (k + ".pt")) for k in proto},
        pamr=False,
        background_threshold=None,
        attention_weight=0,
        purity=0.8,
        crop=448,
        stride=224,
        max_width=2048,
        dense_grid=32,
        pixel_grid=448,
        visual_model="dinov2_vitb14_reg",
        protocol_version=1,
    )
    print(f"OK  {ds}: {len(pairs)} images, {len(names)} classes")
    return (cfg, names, proto, pairs), info


def path_for(a, ds, m):
    return a.out / m / f"seed_{a.seed}" / (ds + ".json")


def save_csv(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(a):
    rows, delta = [], []
    for ds in a.benchmarks:
        group = [read_json(path_for(a, ds, m)) for m in a.methods]
        seen = {}
        for m, r in zip(a.methods, group):
            if (r["method"], r["dataset"], r["seed_index"], r["max_images"]) != (
                m,
                ds,
                a.seed,
                a.limit,
            ):
                raise ValueError(f"Unexpected result file: {ds}/{m}")
            keys = COUNTS + [
                "num_images",
                "data_list_sha256",
                "dataset_config_sha256",
                "text_sha256",
                "classes",
                "protocol_version",
            ]
            if any(r[k] != group[0][k] for k in keys):
                raise ValueError(f"Different inputs or dense denominators: {ds}/{m}")
            for key, info in r["mappings"].items():
                if seen.setdefault(key, info) != info:
                    raise ValueError(f"Inconsistent {key} mapping at {ds}/{m}")
                for field in ("seed", "index_sha256", "split"):
                    if seen.setdefault(field, info[field]) != info[field]:
                        raise ValueError(f"Inconsistent {field} at {ds}/{m}")
            if r["dinov3"] and seen.setdefault("dinov3", r["dinov3"]) != r["dinov3"]:
                raise ValueError(f"Inconsistent DINOv3 identity at {ds}/{m}")
            rows.append({k: r[k] for k in FIELDS})
        if "e2_t3" in a.methods:
            base = group[a.methods.index("e2_t3")]
            for r in group:
                if r is base:
                    continue
                delta.append(
                    dict(
                        dataset=ds,
                        method=r["method"],
                        seed_index=a.seed,
                        **{k: None if None in (r[k], base[k]) else r[k] - base[k] for k in METRICS},
                    )
                )
    means = []
    for m in a.methods:
        group = [r for r in rows if r["method"] == m]
        avg = dict(method=m, seed_index=a.seed, datasets=len(group))
        for k in METRICS:
            values = [r[k] for r in group]
            avg[k] = statistics.mean(values) if None not in values else None
        means.append(avg)
    save_csv(a.out / "summary.csv", rows, FIELDS)
    save_csv(a.out / "delta_vs_e2_t3.csv", delta, FIELDS[:3] + METRICS)
    save_csv(a.out / "macro_avg.csv", means, ["method", "seed_index", "datasets"] + METRICS)
    write_json(a.out / "summary.json", dict(rows=rows, macro_avg=means, delta_vs_e2_t3=delta))
    print(a.out / "summary.csv")


def main():
    a = arguments()
    if a.stage == "summary":
        return summarize(a)
    dual = any(b.endswith("v3") for b in needed(a.methods))
    src = source_identity() if dual else None
    models, meta = load(a, src[2] if src else None)
    sets = {d: prepare(a, d) for d in a.benchmarks}
    write_json(
        a.out / "preflight.json",
        dict(
            mappings=meta, dinov3=src[2] if src else None, datasets={k: v[1] for k, v in sets.items()}
        ),
    )
    if a.stage == "check":
        return
    encoders = {}
    for ds, (data, info) in sets.items():
        pending, headers = [], {}
        for m in a.methods:
            branches = METHODS[m]
            headers[m] = dict(
                **info,
                method=m,
                mappings={source(b): meta[source(b)] for b in branches},
                dinov3=src[2] if len(branches) > 1 else None,
            )
            path = path_for(a, ds, m)
            if path.is_file() and not a.redo:
                old = read_json(path)
                if any(old.get(k) != v for k, v in headers[m].items()) or set(FIELDS) - old.keys():
                    raise ValueError(f"Stale result {path}. Choose another STEP29_ROOT or --redo")
                print("Reusing", path)
            else:
                pending.append(m)
        if not pending:
            continue
        if not encoders:
            if a.device.type == "cuda":
                torch.cuda.set_device(a.device.index or 0)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            encoders["v2"] = DINOv2Reg(a.device, model_name="dinov2_vitb14_reg")
        if "v3" not in encoders and any(len(METHODS[m]) == 2 for m in pending):
            encoders["v3"] = DINOv3(a.device, src)
        reports = evaluate(a, ds, *data, models, encoders, pending)
        for m, r in reports.items():
            write_json(path_for(a, ds, m), dict(**headers[m], **r))
            print(ds, m, {k: r[k] for k in METRICS}, r["scorers"])
    summarize(a)


if __name__ == "__main__":
    main()
