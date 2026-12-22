"""Launch from the repository root. See README.md for shell variables."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path("outputs/ah_consensusalign_multiview")
CONFIG = Path("src/ovss/configs")
DATASETS = "voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60"
env = os.getenv


def flag(name, default="0"):
    value = env(name, default)
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["check", "selftest", "alignment", "ovss", "verify",
                                     "verify_alignment", "verify_ovss", "summary"])
    p.add_argument("--mode", default=env("MODE", "fast"))
    a = p.parse_args()
    if a.mode not in ("fast", "exact", "reference"):
        p.error("MODE must be fast, exact or reference")
    a.verify = a.stage.startswith("verify")
    if a.verify and a.mode == "reference":
        p.error("Verify fast or exact against reference")
    a.seeds = [int(v) for v in env("SEED_INDICES", "0").split()]
    if not a.seeds or min(a.seeds) < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Use distinct nonnegative SEED_INDICES")
    a.datasets = env("BENCHMARKS", "voc20" if a.verify else DATASETS).split()
    if not a.datasets or not set(a.datasets) <= set(DATASETS.split()):
        p.error("Invalid BENCHMARKS")
    a.source = Path(env("SOURCE_ROOT", str(ROOT/"e2_t3"))).expanduser()
    a.out = Path(env("OUT_ROOT", str(ROOT/"e2_t3_fast"))).expanduser()/a.mode
    if a.verify:
        a.out = a.out/"verify"
    if a.out.resolve() == a.source.resolve() or a.source.resolve() in a.out.resolve().parents:
        p.error("Choose an output path outside the source run")
    a.data = Path(env("DATA_ROOT", "data")).expanduser()
    a.manifest = Path(env("MANIFEST_ROOT", "configs/attention_consensus_e2_t3")).expanduser()/"val/e2_t3.json"
    a.device = torch.device(env("DEVICE", "cuda:0"))
    a.bi = int(env("IMAGE_BLOCK", env("BLOCK_SIZE", "2048")))
    a.bt = int(env("CAPTION_BLOCK", "8192"))
    a.batch = int(env("CROP_BATCH_SIZE", "4"))
    a.chunk = int(env("CLASS_CHUNK", "30"))
    if min(a.bi, a.bt, a.batch, a.chunk) <= 0:
        p.error("Block and batch sizes must be positive")
    a.bg = float(env("BG_THRESHOLD")) if env("BG_THRESHOLD") else None
    a.pamr, a.profile, a.skip = flag("PAMR"), flag("PROFILE"), flag("SKIP_EXISTING")
    a.prefetch = flag("PREFETCH", "1")
    if a.pamr and a.chunk % 30:
        p.error("With PAMR use CLASS_CHUNK=30 or a multiple of 30")
    return a


def limit(a, align):
    if a.verify:
        n = int(env("VERIFY_ROWS", "128") if align else env("VERIFY_IMAGES", "4"))
        if n < (2 if align else 1):
            raise ValueError("Invalid verification sample size")
    else:
        n = int(env("MAX_ROWS" if align else "MAX_IMAGES", "0"))
        if n < 0:
            raise ValueError("Negative limit")
    return n


def config(ds):
    return CONFIG / (ds + (".json" if ds in ("voc20", "voc21") else ".local.json"))


def main():
    a = args()
    if a.stage == "summary":
        subprocess.run([sys.executable, "-m", "ovss.attention_consensus.e2_t3.summarize",
                        "--output-root", str(a.out), "--seeds", *map(str, a.seeds)], check=True)
        return
    if a.device.type == "cuda":
        torch.cuda.set_device(a.device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print(torch.cuda.get_device_name(a.device), torch.__version__)
    if a.stage == "selftest":
        from .selftest import run
        run(a.device)
        return
    print("source", a.source, "output", a.out, "mode", a.mode)
    if a.stage == "check":
        from consensusalign.core import ConsensusAlign
        from ovss.common import read_json, resolve_classes
        from .ovss import files, prototypes
        for k in a.seeds:
            model = ConsensusAlign.load(a.source/f"seed_{k}/model.pt")
            v, t = (model.state[m]["order"] for m in ("vision", "text"))
            if (len(v), len(t)) != (12, 3) or model.interface(v[0], t[0]).weight.shape != (768,768):
                raise ValueError("Expected standard E2-T3 12x3, 768-D checkpoint")
            print("checkpoint OK", k)
        print("Alignment manifest", a.manifest, "found" if a.manifest.is_file() else "MISSING")
        a.limit = 1
        for ds in a.datasets:
            path = config(ds)
            cfg = read_json(path)
            prototypes(a.source/"text"/ds, resolve_classes(cfg, path))
            for f in files(a, cfg)[0]:
                if not f.is_file():
                    raise FileNotFoundError(f)
            print(ds, "prototypes and first sample OK")
        return
    if a.stage in ("verify", "verify_alignment", "alignment"):
        from .alignment import evaluate
        a.limit = limit(a, True)
        for k in a.seeds:
            target = a.out/f"seed_{k}/alignment.json"
            if a.skip and not a.limit and target.is_file() and target.stat().st_size:
                print("Skipping", target)
            else:
                evaluate(a, k)
    if a.stage in ("verify", "verify_ovss", "ovss"):
        from .ovss import evaluate
        a.limit = limit(a, False)
        for ds in a.datasets:
            suffix = "_dense" + ("_pamr" if a.pamr else "")
            if a.bg is not None and ds in ("voc21","context60"):
                suffix += "_bgthr_" + str(a.bg)
            if a.limit:
                suffix += f"_smoke_{a.limit}"
            targets = {}
            for k in a.seeds:
                path = a.out/f"seed_{k}"/(ds+suffix+".json")
                if a.skip and not a.verify and path.is_file() and path.stat().st_size:
                    print("Skipping", path)
                else:
                    targets[k] = path
            if targets:
                evaluate(a, ds, config(ds), targets)


if __name__ == "__main__":
    main()
