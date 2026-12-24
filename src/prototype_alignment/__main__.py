"""Run from the repository root using bash src/prototype_alignment/run.sh."""
import argparse
import os
from pathlib import Path
import re
import torch

from .evaluate import FastMapping, evaluate_prototypes, summarize
from .prototypes import (VISUAL, TEXT, CACHE, SOURCE, output_path, read,
                         prepare_text_prototypes, prepare_visual_prototypes)

BENCHMARKS = ("voc20", "context59", "coco_stuff171", "ade150")


def locations(path, seeds):
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    folder = p.parent if p.is_file() or p.name == "native_mappings" else p
    label = re.fullmatch(r"seed_(\d+)", folder.name)
    single = label or p.is_file() or (folder/"model.pt").exists() or p.name == "native_mappings"
    if single:
        seed = int(label[1]) if label else (seeds or [0])[0]
        if seeds and seeds != [seed]:
            raise ValueError("Use the parent run directory when selecting multiple seeds")
        return folder.parent if label else folder, {seed:p}
    if (p/"models").is_dir() and not (p/"seed_0").exists():
        p = p/"models"
    return p, {i:p/f"seed_{i}" for i in seeds or [0]}


def load_mapping(path, index):
    mapping = FastMapping(path)
    run_dir = mapping.path.parent
    if (run_dir/"run.json").is_file():
        details = read(run_dir/"run.json")
        if (int(details.get("seed_index", index)) != index or
                details.get("seed", mapping.info["training_seed"]) != mapping.info["training_seed"]):
            raise ValueError(f"Mapping seed does not match run.json: {path}")
    return mapping


def verify_sibling(mapping, device):
    g = torch.Generator().manual_seed(43)
    x = torch.nn.functional.normalize(torch.randn(13,768,generator=g), dim=1).to(device)
    q = {k: torch.nn.functional.normalize(torch.randn(13,768,generator=g),dim=1) for k in TEXT}
    s = mapping(x,q)
    print("Synthetic scoring check", mapping.info["mode"], "vs DenseScorer", mapping.info["max_reference_error"])
    if not mapping.path.is_dir() or not (mapping.path.parent/"model.pt").is_file():
        return
    ref = FastMapping(mapping.path.parent/"model.pt")
    if ref.info["training_seed"] != mapping.info["training_seed"]:
        raise ValueError("Different checkpoint seeds")
    t = ref(x,q)
    torch.testing.assert_close(s, t, rtol=0, atol=1e-5)
    print("native vs model.pt (synthetic inputs) max abs error", (s-t).abs().max().item())


def main(argv=None):
    env = os.getenv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check-mapping", "check", "prepare", "eval", "all"))
    p.add_argument("--mapping", default=env("SOURCE_ROOT", SOURCE))
    p.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS,
                   default=env("BENCHMARKS"," ".join(BENCHMARKS)).split())
    p.add_argument("--seed-indices", type=int, nargs="+",
                   default=[int(k) for k in env("SEED_INDICES","").split()])
    p.add_argument("--text-root", default=env("TEXT_ROOT"), help="Folder containing <benchmark>/<encoder>.pt")
    p.add_argument("--visual-encoder", choices=[VISUAL], default=VISUAL)
    p.add_argument("--text-encoders", nargs="+", choices=TEXT, default=list(TEXT))
    p.add_argument("--data-root", default=env("DATA_ROOT","data"))
    p.add_argument("--cache-root", default=env("PROTOTYPE_ROOT", CACHE))
    p.add_argument("--output-root", default=env("PROTOTYPE_OUTPUT"))
    p.add_argument("--device", default=env("DEVICE","cuda:0"))
    p.add_argument("--max-images", type=int, default=int(env("MAX_IMAGES","0")))
    p.add_argument("--batch", type=int, default=int(env("CROP_BATCH_SIZE","4")))
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--class-ids", type=Path, help='JSON object mapping benchmark to common class IDs')
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--skip-existing", action="store_true", help="Default behavior for compatible prototypes")
    a = p.parse_args(argv)
    if (a.max_images < 0 or min(a.batch,a.chunk) < 1 or any(i < 0 for i in a.seed_indices)
            or len(set(a.seed_indices)) != len(a.seed_indices) or not a.benchmarks
            or not set(a.benchmarks) <= set(BENCHMARKS) or len(set(a.benchmarks)) != len(a.benchmarks)
            or (a.rebuild and a.skip_existing)):
        p.error("Invalid or duplicate arguments")
    if a.stage != "prepare" and set(a.text_encoders) != set(TEXT):
        p.error("E2-T3 requires all three text encoders")
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if a.stage == "prepare":
        root, paths = Path(a.mapping).expanduser(), {}
    else:
        root, paths = locations(a.mapping, a.seed_indices)
    text_root = Path(a.text_root).expanduser() if a.text_root else root/"text"
    if not a.text_root and not text_root.is_dir():
        text_root = Path(SOURCE)/"text"
    if a.stage in ("check-mapping", "check", "all"):
        for i,path in paths.items():
            obj = load_mapping(path, i)
            print("OK 36 mappings", obj.path, "seed", obj.info["training_seed"])
            verify_sibling(obj, device)
            del obj
    if a.stage == "check-mapping":
        return
    if a.stage == "check":
        from ovss.attention_consensus.e2_t3_fast.ovss import files, prototypes
        from .prototypes import dataset
        from types import SimpleNamespace
        for ds in a.benchmarks:
            cfg, classes = dataset(ds)
            prototypes(text_root/ds, classes)
            for f in files(SimpleNamespace(data=Path(a.data_root).expanduser(), limit=1), cfg)[0]:
                if not f.is_file():
                    raise FileNotFoundError(f)
            print("OK", ds, len(classes), "classes, text cache and first image/mask")
        return
    if a.stage in ("prepare", "all"):
        from ovss.dino_backend import DINOv2Reg
        from functools import lru_cache
        @lru_cache(maxsize=1)
        def encoder():
            return DINOv2Reg(device, model_name="dinov2_vitb14_reg")
        for ds in a.benchmarks:
            prepare_text_prototypes(ds, text_root, cache_root=a.cache_root, text_encoders=a.text_encoders,
                                    rebuild=a.rebuild)
        for ds in a.benchmarks:
            prepare_visual_prototypes(ds, device=device, data_root=a.data_root, cache_root=a.cache_root,
                                      limit=a.max_images, batch=a.batch, chunk=a.chunk, rebuild=a.rebuild,
                                      encoder_factory=encoder)
        encoder.cache_clear()
        if a.stage == "prepare":
            return
    public = Path("outputs").resolve()
    out = output_path(a.output_root or (root if public in root.resolve().parents else public/"prototype_alignment"))
    if a.max_images:
        out = out/f"smoke_{a.max_images}"
    selected = read(a.class_ids) if a.class_ids else None
    reports = []
    for i,path in paths.items():
        model = load_mapping(path,i)
        for ds in a.benchmarks:
            target = out/f"seed_{i}"/"prototype_alignment"/ds
            result = evaluate_prototypes(ds, model, device=device, cache_root=a.cache_root,
                                         output_dir=target, limit=a.max_images, seed_index=i,
                                         class_ids=selected[ds] if selected is not None else None)
            reports.append(result["report"])
            print(ds, "seed", i, model.info["mode"], result["metrics"], target)
        del model
    summarize(out/"prototype_summary.csv", reports)
    print("Summary of requested seeds and datasets:", out/"prototype_summary.csv")


if __name__ == "__main__":
    main()
