"""Share the frozen encoder across arms. Only pooling depends on the arm."""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ovss.dino_backend import DINOv2Reg, get_last_attention_module
from ..common import atomic_torch_save, read_json, write_json
from ..extraction.extract_dino_attention import IndexedImages, encode_views
from ..e2_t3.build_manifest import build

ARMS = dict(raw=1., double=None, t025=.25, t05=.5, t075=.75, t15=1.5, t2=2.)
METRICS = ("entropy", "effective_patches", "head_diversity")
MODEL = "dinov2_vitb14_reg"


@torch.inference_mode()
def encode(encoder, images):
    # The public encoder returns probabilities. Capture pre-softmax logits
    # instead to match extraction.encode_views even for underflowed weights.
    attn = get_last_attention_module(encoder.model)
    captured = []
    hook = attn.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        patches, _ = encoder.encode(images, need_attention=False)
    finally:
        hook.remove()
    x, = captured
    b, n, d = x.shape
    h = attn.num_heads
    p = patches.shape[1]
    if (p, d, h) != (1024, 768, 12) or n <= p:
        raise ValueError(f"Unexpected DINO shape {x.shape}, {patches.shape}, heads={h}")
    qkv = attn.qkv(x.to(attn.qkv.weight.dtype)).reshape(b, n, 3, h, d // h)
    q, k, _ = qkv.transpose(1, 3).unbind(2)
    scale = float(getattr(attn, "scale", (d // h) ** -.5))
    scores = (q[:, :, :1].float() @ k.float().transpose(-2, -1)).squeeze(2) * scale
    return patches.float(), scores[:, :, -p:]


def weights(scores, arm):
    t = ARMS[arm]
    if t is None:
        return scores.softmax(-1).softmax(-1)
    return (scores / t).softmax(-1)


def pool(patches, scores, arm):
    w = weights(scores, arm)
    f = F.normalize(torch.einsum("bhp,bpd->bhd", w, patches), dim=-1)
    entropy = -(w * w.clamp_min(1e-38).log()).sum(-1) / math.log(w.size(-1))
    effective = w.square().sum(-1).reciprocal()
    # Average cosine over ordered off-diagonal pairs, per image.
    h = f.size(1)
    gram = f @ f.transpose(1, 2)
    diversity = 1 - (gram.sum((1, 2)) - gram.diagonal(dim1=1, dim2=2).sum(1)) / (h * (h-1))
    stats = torch.stack((entropy.mean(1), effective.mean(1), diversity), 1)
    return f, stats


def batches(info, start, stop, device):
    ds = IndexedImages(info["index"]["images"], info["images"], 448)
    return DataLoader(ds, sampler=range(start, stop), batch_size=int(os.getenv("BATCH_SIZE", "16")),
                      num_workers=int(os.getenv("WORKERS", "4")), pin_memory=device.type == "cuda")


@torch.inference_mode()
def check_raw(encoder, info, device):
    images, _ = next(iter(batches(info, 0, min(2, len(info["index"]["images"])), device)))
    x, scores = encode(encoder, images)
    raw, _ = pool(x, scores, "raw")
    ref = encode_views(encoder.model, get_last_attention_module(encoder.model), images, device)[:, 2:]
    diff = (raw.half().cpu().float() - ref.float()).abs().max().item()
    print("Raw vs E2-T3 max abs diff (FP16):", diff)
    torch.testing.assert_close(raw.half().cpu().float(), ref.float(), atol=2e-4, rtol=1e-3)


def prepare(info, arms, root, split, get_encoder, device):
    ids = info["index"]["image_ids"]
    n = len(ids)
    folders = {a: root/a/"cache"/split for a in arms}
    progress, buffers = {}, {}
    for a, folder in folders.items():
        folder.mkdir(parents=True, exist_ok=True)
        signature = dict(arm=a, temperature=ARMS[a], image_index_sha256=info["sha"],
                         model_name=MODEL, image_size=448, image_root=str(info["images"].resolve()),
                         text={k: str(v.resolve()) for k, v in info["text"].items()}, version=1)
        sig = folder/"settings.json"
        if sig.exists() and read_json(sig) != signature:
            raise RuntimeError(f"Cache inputs changed at {sig}. Select a fresh STEP26_ROOT.")
        write_json(sig, signature)
        manifest = root/a/"manifests"/split/"e2_t3.json"
        if (folder/"stats.json").exists() and manifest.exists() and all(
                (folder/f"head{h:02d}.pt{ext}").is_file()
                for h in range(12) for ext in ("", ".meta.json")):
            print("Reuse", manifest)
            continue
        state = folder/"progress.json"
        tmp = folder/"heads.f16"
        resume = state.exists() and tmp.exists()
        progress[a] = read_json(state) if resume else dict(rows=0, sums=[0., 0., 0.])
        buffers[a] = np.memmap(tmp, dtype=np.float16, mode="r+" if resume else "w+",
                               shape=(n, 12, 768))
    if not buffers:
        return
    start = min(s["rows"] for s in progress.values())
    if start < n:
        encoder = get_encoder()
        loader = batches(info, start, n, device)
        checkpoint = start
        for imgs, idx in tqdm(loader, desc=split):
            stop = start + len(imgs)
            if not torch.equal(idx, torch.arange(start, stop)):
                raise RuntimeError("Image order changed")
            patches, scores = encode(encoder, imgs)
            for a, buf in buffers.items():
                state = progress[a]
                offset = state["rows"] - start
                if offset >= len(imgs):
                    continue
                if offset < 0:
                    raise RuntimeError("Non-contiguous cache")
                f, stats = pool(patches[offset:], scores[offset:], a)
                if not torch.isfinite(stats).all() or (f.norm(dim=-1) < .99).any():
                    raise RuntimeError(f"Invalid features {a}, rows {start}:{stop}")
                buf[state["rows"]:stop] = f.half().cpu().numpy()
                state["sums"] = (np.array(state["sums"]) + stats.double().sum(0).cpu().numpy()).tolist()
                state["rows"] = stop
            if stop - checkpoint >= 1024 or stop == n:
                for a, buf in buffers.items():
                    buf.flush()
                    write_json(folders[a]/"progress.json", progress[a])
                checkpoint = stop
            start = stop
        del buf

    for a in list(buffers):
        folder = folders[a]
        if progress[a]["rows"] != n:
            raise RuntimeError("Incomplete extraction")
        for h in range(12):
            path = folder/f"head{h:02d}.pt"
            data = torch.from_numpy(buffers[a][:, h].copy())
            atomic_torch_save(data, path)
            write_json(str(path)+".meta.json", dict(**read_json(folder/"settings.json"),
                       image_ids=ids, view=f"attention_head_{h:02d}", feature_shape=list(data.shape),
                       dtype=str(data.dtype), prefix_tokens_excluded_from_attention=True, patch_tokens=1024))
        manifest = root/a/"manifests"/split/"e2_t3.json"
        build(info["path"], folder, info["text"], manifest)
        report = dict(zip(METRICS, [s/n for s in progress[a]["sums"]]))
        write_json(folder/"stats.json", dict(arm=a, split=split, images=n, **report))
        print(a, split, report)
        buffers.pop(a)
        (folder/"progress.json").unlink(missing_ok=True)
        (folder/"heads.f16").unlink()
