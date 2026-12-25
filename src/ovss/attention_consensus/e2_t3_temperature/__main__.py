"""Step26 driver. Run from the MultiViewSeg repository root."""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from consensusalign.data import read_manifest, reduce_embeddings
from ovss.dino_backend import DINOv2Reg
from ..common import read_index, read_json, resolve_index_path, sha256_file, write_json
from ..e2_t3.encoders import MODELS
from ..e2_t3_fast.__main__ import DATASETS, config
from ..extraction.build_manifest import feature_meta
from .features import ARMS, METRICS, MODEL, check_raw, prepare

env = os.getenv
ROOT = Path(env("STEP26_ROOT", "outputs/ah_consensusalign_multiview/e2_t3_temperature")).expanduser()
BASE = Path(env("BASE_MANIFEST", "configs/attention_consensus_e2_t3")).expanduser()
TEXT = Path(env("BASE_CLASSES", "outputs/ah_consensusalign_multiview/e2_t3/text")).expanduser()
DEVICE = torch.device(env("DEVICE", "cuda:0"))
ARMS_RUN = env("ARMS", "raw double t05 t075 t2").split()
SEEDS = env("SEED_INDICES", "0").split()
DATASETS_RUN = env("BENCHMARKS", "voc20 context59 coco_stuff171 ade150").split()
PKG = "ovss.attention_consensus."
FAST = "e2_t3_fast"


def run(module, *args, **overrides):
    cmd = [sys.executable, "-B", "-u", "-m", PKG+module, *map(str, args)]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, **{k:str(v) for k,v in overrides.items()}})


def inputs(split):
    source = BASE/split/"e2_t3.json"
    m = read_manifest(source)
    path = resolve_index_path(source, m)
    index, sha = read_index(path), sha256_file(path)
    if sha != m["image_index_sha256"] or set(m["text"]) != set(MODELS):
        raise ValueError(f"Incorrect baseline index or text views: {source}")
    text = {k:Path(v["path"]) for k,v in m["text"].items()}
    for k, p in text.items():
        meta = feature_meta(p, index["image_ids"], sha)
        if meta.get("model_name") != MODELS[k] or meta.get("image_index_sha256") != sha:
            raise ValueError(f"Unexpected text encoder or index: {p}")
    key, folder = split.upper()+"_IMAGES", split+"2014"
    data = Path(env("DATA_ROOT", "data")).expanduser()
    roots = [Path(env(key)).expanduser()] if env(key) else [
        data/sub/folder for sub in ("", "coco2014", "coco2014/images", "coco", "coco/images", "images")]
    for images in roots:
        if all((images/index["images"][i]["file_name"]).is_file() for i in (0, -1)):
            print(split, len(index["images"]), "rows", path, images)
            return dict(path=path, index=index, sha=sha, images=images, text=text)
    raise FileNotFoundError(f"Set {key} to the directory containing {index['images'][0]['file_name']}")


def classes():
    for ds in DATASETS_RUN:
        files = [k+".pt"+s for k in MODELS for s in ("", ".meta.json")]
        shared = ROOT/"text"/ds
        if not all((shared/f).is_file() for f in files):
            if all((TEXT/ds/f).is_file() for f in files):
                shared.mkdir(parents=True, exist_ok=True)
                for f in files:
                    shutil.copy2(TEXT/ds/f, shared/f)
            else:
                run("e2_t3.encode_classes", "--dataset-config", config(ds),
                    "--out-dir", shared, "--device", DEVICE)
        from ..e2_t3_fast.ovss import prototypes
        from ovss.common import resolve_classes
        prototypes(shared, resolve_classes(read_json(config(ds)), config(ds)))
        for a in ARMS_RUN:
            dest = ROOT/a/"models"/"text"/ds
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(shared/f, dest/f)


def train(a):
    base = ROOT/a
    manifest = base/"manifests/train/e2_t3.json"
    for k in SEEDS:
        d = base/"models"/f"seed_{k}"
        if all((d/f).is_file() for f in ("model.pt", "run.json", "native_mappings/index.json")):
            print("Reuse", d)
        else:
            run("training.train_consensus", "--manifest", manifest, "--output", d/"model.pt",
                "--seed-index", k, "--workers", env("WP_WORKERS","4"), "--threads", env("WP_THREADS","4"))
        r = read_json(d/"run.json")
        if (not r["strict_unpaired"] or r["num_pairs"] or r["anchors"] or r["split"]["intersection"]
                or r["seed_index"] != int(k) or Path(r["manifest"]) != manifest.resolve()
                or r["image_index_sha256"] != read_json(manifest)["image_index_sha256"]):
            raise RuntimeError(f"Unexpected training protocol or manifest: {d}")


def fast(a, stage):
    base = ROOT/a
    run(FAST, stage, SOURCE_ROOT=base/"models", MANIFEST_ROOT=base/"manifests",
        OUT_ROOT=base/"eval", MODE="fast", DEVICE=DEVICE, PAMR=0, BG_THRESHOLD="",
        SEED_INDICES=" ".join(SEEDS), BENCHMARKS=" ".join(DATASETS_RUN))


def compare():
    rows, splits = [], {}
    for a in ARMS_RUN:
        base = ROOT/a
        stats = read_json(base/"cache/val/stats.json")
        s = read_json(base/"eval/fast/summary.json")
        group = []
        for k in SEEDS:
            split = read_json(base/"models"/f"seed_{k}"/"run.json")["split"]
            if split != splits.setdefault(k, split) or split["intersection"]:
                raise ValueError(f"Training split mismatch for {a}, seed {k}")
            scores = {ds:s["ovss_per_seed"][ds+"_dense"][k] for ds in DATASETS_RUN}
            group.append({**s["alignment_seeds"][k]["all"], **scores, "Avg":st.mean(scores.values())})
        row = dict(arm=a, seeds=" ".join(SEEDS), **{m:stats[m] for m in METRICS})
        for metric in group[0]:
            vals = [r[metric] for r in group]
            row[metric] = st.mean(vals)
            row[metric+"_std"] = st.stdev(vals) if len(vals)>1 else None
        rows.append(row)
        print(a, "FOSCTTM", row["foscttm"], "Avg", row["Avg"])
    path = ROOT/"comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(ROOT/"comparison.json", dict(arms=ARMS_RUN, datasets=DATASETS_RUN,
               seed_indices=SEEDS, diagnostics_split="val", rows=rows))
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices="selftest check prepare classes train verify alignment ovss summary all".split())
    stage = p.parse_args().stage
    for items, allowed in ((ARMS_RUN, ARMS), (SEEDS, "0 1 2 3 4".split()), (DATASETS_RUN, DATASETS.split())):
        if not items or len(items) != len(set(items)) or not set(items).issubset(allowed):
            p.error(f"Expected distinct selections from {list(allowed)}, got {items}")
    if stage in ("summary","all") and any(int(env(k,"0")) for k in ("MAX_ROWS","MAX_IMAGES")):
        p.error("Use separate alignment/ovss stages for smoke tests. Summary requires full results.")
    print(stage, ARMS_RUN, "seeds", SEEDS, DATASETS_RUN, ROOT, flush=True)
    if stage == "selftest":
        from .selftest import test
        test(DEVICE)
        run(FAST, "selftest", DEVICE=DEVICE, MODE="fast")
        return
    if stage in ("check", "prepare", "all"):
        from ..training import train_consensus
        from ..e2_t3_fast import alignment, ovss
        info = {s:inputs(s) for s in ("train", "val")}
        if set(info["train"]["index"]["image_ids"]) & set(info["val"]["index"]["image_ids"]):
            raise ValueError("Train and validation IDs overlap")
        encoder = None
        def get_encoder():
            nonlocal encoder
            if encoder is None:
                encoder = DINOv2Reg(DEVICE, model_name=MODEL)
                check_raw(encoder, info["train"], DEVICE)
            return encoder
        if stage == "check":
            # Probe the upstream loader's actual CPU dtype path before extraction.
            reduce_embeddings(torch.ones(2, 768, dtype=torch.float16))
            get_encoder()
            opts = SimpleNamespace(data=Path(env("DATA_ROOT","data")).expanduser(), limit=1)
            for ds in DATASETS_RUN:
                for path in ovss.files(opts, read_json(config(ds)))[0]:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                print(ds, "first image and mask found")
            print("Step26 input and raw checks passed. Use verify after training for downstream checks.")
            return
        for split in info:
            prepare(info[split], ARMS_RUN, ROOT, split, get_encoder, DEVICE)
        del info, encoder
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    if stage == "prepare":
        return
    if stage in ("classes", "ovss", "verify", "all"):
        classes()
        if stage == "classes":
            return
    for a in ARMS_RUN:
        print("Arm", a, flush=True)
        if stage in ("train","all"):
            train(a)
        if stage == "verify":
            fast(a, "check")
            fast(a, "verify")
        for task in ("alignment","ovss","summary"):
            if stage in (task, "all"):
                fast(a, task)
    if stage in ("summary", "all"):
        compare()


if __name__ == "__main__":
    main()
