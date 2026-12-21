"""Run from the ConsensusAlign root. Requires Step20 head_cluster.py and Step18 HISD."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

BASE = Path("src/ovss/attention_consensus")
T3 = BASE / "e2_t3/run.sh"
HISD = BASE / "e2_t3_hisd"
sys.path[:0] = [str((BASE / "e2_t3_head_cluster").resolve()), str(Path("src").resolve())]
import torch
from head_cluster import GLOBAL, INSTANCE, fit, transform
from consensusalign.data import read_manifest, read_tensor, seed_at
from ovss.attention_consensus.common import (
    atomic_torch_save, make_unpaired_split, read_json, resolve_index_path,
    validate_manifest_identity, write_json,
)


def select(source, folder, i, mode):
    seed = int(seed_at(i))
    marker = folder / "selection.json"
    if marker.exists():
        info = read_json(marker)
        if (info["mode"], info["seed_index"], info["split"]["seed"], info["source"]) != (
                mode, i, seed, str(source.resolve())):
            raise ValueError("Incompatible cached selection. Choose another STEP20_ROOT.")
        for split in ("train", "val"):
            path = folder / split / "e2_t3.json"
            validate_manifest_identity(path, read_manifest(path))
        print("Reusing", marker, flush=True)
        return
    if (folder / f"seed_{i}/model.pt").exists():
        raise FileExistsError("Model without selection. Choose another STEP20_ROOT.")
    names = [f"dinov2_b_head{j:02d}" for j in range(12)]
    stats = {}
    for split in ("train", "val"):
        path = source / split / "e2_t3.json"
        m = read_manifest(path)
        if (m["layout"] != "paired-corpus" or set(m["vision"]) != set(names)
                or set(m["text"]) != {"mpnet", "clip_vitl14", "distilroberta"}):
            raise ValueError(f"Expected original 12-head E2-T3 manifest at {path}")
        rows, sha = validate_manifest_identity(path, m)
        ids = [str(r["image_id"]) for r in rows]
        if split == "train":
            use, _, report = make_unpaired_split(ids, seed)
        else:
            use = torch.arange(len(ids))
        print(mode, split, "visual rows", len(use), flush=True)
        for j, name in enumerate(names):
            t = read_tensor(m["vision"][name]["path"])
            if t.shape != (len(ids), 768) or not t.is_floating_point():
                raise ValueError(f"Bad feature shape or type for {name}")
            if j == 0:
                x = t.new_empty((len(use), 12, 768))
            if t.dtype != x.dtype:
                raise ValueError("Head dtypes disagree")
            x[:, j] = t.index_select(0, use)
        if split == "train":
            plan = fit(x, seed=seed)
        y = transform(x, plan, mode, stats=stats if split == "train" else None)
        del x
        out = folder / split
        out.mkdir(parents=True, exist_ok=True)
        views = {}
        for j in range(5):
            key = f"rank{j:02d}"
            file = out / (key + ".pt")
            buf = y.new_zeros((len(ids), 768))
            buf[use] = y[:, j]
            atomic_torch_save(buf, file)
            write_json(str(file) + ".meta.json", dict(image_ids=ids, image_index_sha256=sha,
                       feature_shape=list(buf.shape), seed=seed, unused_rows_zero=split == "train"))
            views[key] = {"path": str(file.resolve())}
            del buf
        del y
        target = out / "e2_t3.json"
        write_json(target, dict(m, vision=views, row_index=str(resolve_index_path(path, m)),
                   experiment="e2_t3_head_cluster_" + mode, seed_index=i))
        validate_manifest_identity(target, read_manifest(target))
    info = dict(mode=mode, seed_index=i, split=report, source=str(source.resolve()),
                views=list(views), mean=stats["inter_distance"])
    write_json(folder / "step20.json", dict(info, plan=plan, train_metrics=stats))
    write_json(marker, info)
    print("Ready", folder, report, flush=True)


def verify(folder, i):
    d = folder / f"seed_{i}"
    run = read_json(d / "run.json")
    meta = read_json(folder / "selection.json")
    maps = read_json(d / "native_mappings/index.json")["mappings"]
    if (run["split"] != meta["split"] or run["num_pairs"] != 0 or run["anchors"] != 0
            or not run["strict_unpaired"] or run["vision_views"] != meta["views"]
            or len(run["text_views"]) != 3 or len(maps) != 15
            or any(not Path(row["path"]).is_file() for row in maps)):
        raise RuntimeError(f"Invalid training outputs at {d}")
    print("Verified 5 x 3 mappings, strict unpaired:", d, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps", nargs="+", choices=["prepare","select","train","alignment",
                   "classes","ovss","summary","all"])
    p.add_argument("--modes", nargs="+", choices=GLOBAL + INSTANCE, default=["global_mean"])
    p.add_argument("--seeds", nargs="+", type=int, choices=range(5), default=[0])
    a = p.parse_args()
    if "all" in a.steps and len(a.steps) != 1:
        p.error("Use all alone")
    steps = ["select","train","classes","ovss","alignment","summary"] if a.steps == ["all"] else a.steps
    for f in (T3, HISD / "ovss.sh", HISD / "summary.py"):
        if not f.is_file():
            raise FileNotFoundError(f)
    torch.set_num_threads(4)
    root = Path(os.getenv("STEP20_ROOT", "outputs/ovss/e2_t3_head_cluster")).resolve()
    if Path("outputs").resolve() not in root.parents:
        p.error("STEP20_ROOT must be under outputs/")
    source = Path(os.getenv("MANIFEST_ROOT", "configs/attention_consensus_e2_t3")).resolve()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    for k, v in dict(DEVICE="cuda:0", PAMR="0", MAX_IMAGES="0", SKIP_EXISTING="1",
                     BENCHMARKS="voc20 context59 coco_stuff171 ade150").items():
        env.setdefault(k, v)
    for step in steps:
        print("Step20", step, flush=True)
        if step in ("prepare","classes"):
            subprocess.run(["bash", str(T3), step], check=True,
                           env=dict(env, OUT_ROOT=str(root/"shared"), MANIFEST_ROOT=str(source)))
            continue
        if step == "summary":
            subprocess.run([sys.executable, str(HISD/"summary.py"), str(root)], check=True, env=env)
            continue
        for i in a.seeds:
            for mode in a.modes:
                folder = root / f"seed_{i}" / mode
                if step == "select":
                    select(source, folder, i, mode)
                    continue
                if not (folder/"selection.json").is_file():
                    raise SystemExit(f"Run select first for {folder}")
                if step != "train":
                    verify(folder, i)
                runner = T3
                if step == "ovss":
                    text = root/"shared/text"
                    if not text.is_dir():
                        raise SystemExit("Run classes first")
                    link = folder/"text"
                    if not link.exists():
                        link.symlink_to(text, target_is_directory=True)
                    if link.resolve() != text.resolve():
                        raise ValueError(f"Unexpected class path: {link}")
                    runner = HISD/"ovss.sh"
                subprocess.run(["bash", str(runner), step], check=True,
                               env=dict(env, OUT_ROOT=str(folder), MANIFEST_ROOT=str(folder),
                                        SEED_INDICES=str(i)))
                if step == "train":
                    verify(folder, i)


if __name__ == "__main__":
    main()
