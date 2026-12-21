"""Cluster cache construction and dispatch into the existing E2-T3 pipeline."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import cluster
from extract import Images, Encoder, probe, batches, similarity, load_reference
from interface import BASE, ROOT, DEST, HERE, MODES, manifest, runner, write_json

DEVICE = os.getenv("DEVICE", "cuda:0")
SEED = int(os.getenv("CLUSTER_SEED", "123"))
STAGES = ("train", "alignment", "classes", "ovss", "summary")


def signature(dataset, heads, split):
    h = hashlib.sha256()
    h.update(np.asarray(dataset.ids, dtype="<i8").tobytes())
    for file in (HERE/"cluster.py", HERE/"extract.py", HERE/"experiment.py"):
        h.update(file.read_bytes())
    return dict(rows=len(dataset), order=dataset.order, split=split, k=12,
                digest=h.hexdigest(), image_root=str(dataset.root), seed=SEED, iterations=20,
                resize=os.getenv("RESIZE","square"), reference=str(heads[0]),
                reference_mtime=heads[0].stat().st_mtime_ns, modes=sorted(MODES))


def check_split(split, encoder, prepare):
    _, heads = manifest(split, MODES[0])
    reference = load_reference(heads[0])
    data = Images(split, len(reference))
    print(split, "rows", len(data), "images", data.root)
    p, a = probe(data, reference, encoder)
    probe_ids = [data.ids[int(j)] for j in torch.linspace(0,len(data)-1,len(p)).long()]
    views = cluster.group(p, probe_ids, MODES, SEED, attention=a)
    for mode, (tokens, labels) in views.items():
        if tokens.shape != (len(p),12,768) or not torch.isfinite(tokens).all():
            raise RuntimeError(f"Invalid probe output for {mode}")
        print("PASS", split, mode, list(tokens.shape))
    if not prepare:
        return
    config = signature(data, heads, split)
    scratch = DEST / "_resume" / split
    state = scratch / "progress.json"
    done = DEST / f"{split}_ready.json"
    for file in (done, state):
        if file.exists() and json.loads(file.read_text())["config"] != config:
            raise RuntimeError(f"Stale cache at {file}. Use a new TAG for a different experiment.")
    if done.exists():
        for mode in MODES:
            cfg, _ = manifest(split, mode)
            if any(not (DEST/mode/"cache"/split/f"head{j:02d}.pt").is_file() for j in range(12)):
                raise ValueError("Missing completed cache files. Use a new TAG.")
            if json.loads((DEST/mode/"manifests"/split/"e2_t3.json").read_text()) != cfg:
                raise ValueError("Baseline manifest changed. Select a fresh TAG.")
        print("Already complete", split)
        return
    scratch.mkdir(parents=True, exist_ok=True)
    start = json.loads(state.read_text())["next"] if state.exists() else 0
    n = len(data)
    def mmap(name, dtype, *shape):
        return np.memmap(scratch/name, dtype=dtype, mode="r+" if start else "w+", shape=(n,*shape))
    cache = {m: mmap(m+".tmp", "float16",12,768) for m in MODES}
    stats = {m: mmap(m+".metrics", "float32", len(cluster.METRICS)) for m in MODES}
    row_cos = mmap("reference.cos", "float32")
    cursor = start
    for step,(imgs, ids) in enumerate(batches(data, start, n, DEVICE), 1):
        end = cursor + len(ids)
        block = slice(cursor, end)
        if ids.tolist() != data.ids[block]:
            raise RuntimeError("Unexpected dataloader order")
        p, a = encoder(imgs)
        sim = similarity(reference[block], p, a)
        if not torch.isfinite(sim).all() or sim.min().item() < 0.95:
            j = int(sim.argmin())
            raise ValueError(f"{split} row {cursor+j} ID {ids[j]} head00 cosine={sim[j].item():.4f}. "
                             "Check row order, image transform and weights before training.")
        row_cos[block] = sim.numpy()
        views = cluster.group(p, ids.tolist(), MODES, SEED, attention=a)
        for mode, (tokens, labels) in views.items():
            cache[mode][block] = tokens.half().cpu().numpy()
            stats[mode][block] = cluster.diagnostics(p, tokens, labels).cpu().numpy()
        cursor = end
        if step % 64 == 0 or cursor == n:
            for buf in [*cache.values(), *stats.values(), row_cos]:
                buf.flush()
            write_json(state, dict(config=config, next=cursor))
            print(f"{split} {cursor}/{n}", flush=True)
    if cursor != n:
        raise RuntimeError("Incomplete data loader")
    for mode in MODES:
        where = DEST/mode/"cache"/split
        where.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            head = torch.from_numpy(cache[mode][:,i].copy())
            if not torch.isfinite(head).all():
                raise RuntimeError("Nonfinite FP16 output")
            file = where/f"head{i:02d}.pt"
            torch.save(head, file.with_suffix(".pt.tmp"))
            file.with_suffix(".pt.tmp").replace(file)
        np.save(where/"image_ids.npy", np.asarray(data.ids, dtype=np.int64))
        np.save(where/"metrics.npy", np.asarray(stats[mode]))
        summary = dict(zip(cluster.METRICS, stats[mode].mean(0, dtype=np.float64).tolist()))
        write_json(where/"diagnostics.json", dict(config=config, mode=mode, means=summary,
                   columns=cluster.METRICS, min_reference_cosine=float(row_cos.min())))
        cfg, _ = manifest(split, mode)
        write_json(DEST/mode/"manifests"/split/"e2_t3.json", cfg)
    write_json(done, dict(config=config, next=n))
    # Close each completed staging buffer before unlinking it.
    for buf in [*cache.values(), *stats.values(), row_cos]:
        buf._mmap.close()
        Path(buf.filename).unlink()
    state.unlink()


def main(stage):
    if not MODES or len(set(MODES)) != len(MODES) or set(MODES)-set(cluster.MODES):
        raise ValueError(f"MODES must be a subset of {cluster.MODES}")
    if stage not in ("all", "check", "prepare", "inspect", *STAGES):
        raise ValueError(f"Unknown stage: {stage}")
    if Path.cwd() != ROOT:
        raise RuntimeError("Use run.sh from the repository")
    print("Base:", BASE, "Destination:", DEST, "Modes:", MODES, flush=True)
    runner(MODES[0])
    if stage in ("all", "check", "prepare", "inspect"):
        split_files = []
        for split in ("train","val"):
            _, heads = manifest(split, MODES[0])
            split_files.append(set(heads.values()))
            print(split, "12 baseline heads, e.g.", heads[0])
        if split_files[0] & split_files[1]:
            raise ValueError("Train/val must not share baseline feature files")
        if stage == "inspect":
            return
        torch.backends.cuda.matmul.allow_tf32 = False
        encoder = Encoder(DEVICE)
        for split in ("train","val"):
            check_split(split, encoder, stage != "check")
        del encoder
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()
    if stage in STAGES or stage == "all":
        for mode in MODES:
            for split in ("train","val"):
                info = json.loads((DEST/f"{split}_ready.json").read_text())["config"]
                if mode not in info["modes"] or info["seed"] != SEED:
                    raise ValueError("Missing mode or different CLUSTER_SEED. Check TAG.")
            for part in (STAGES if stage == "all" else (stage,)):
                runner(mode, part)


if __name__ == "__main__":
    main(sys.argv[1])
