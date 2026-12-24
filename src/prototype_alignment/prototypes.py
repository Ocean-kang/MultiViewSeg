"""Streaming image-balanced class prototypes for horizontal sliding windows.

Use one accumulator per split. For each image call update ONCE with all its
unmapped patch tokens [windows, patches, dim], the original remapped GT [H,W],
and the starts and (resized_height, resized_width) returned by Fast windows().
The accumulator is model-independent. Cache preparation uses the Fast OVSS backend.
"""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def owned_masks(gt, starts, hw, *, crop=448, ignore=255):
    """Nearest resize, then assign each pixel to the closest window center.

    Pixel centers are x+0.5. At an exact midpoint the left crop wins.
    The starts may be unaligned to the patch grid, including the last crop.
    """
    h, w = hw
    starts = list(starts)
    if (gt.ndim != 2 or not 0 < h <= crop or w < 1 or not starts or starts[0] != 0
            or starts[-1] != max(0, w - crop)
            or any(not 0 < b - a <= crop for a, b in zip(starts, starts[1:]))):
        raise ValueError("Expected a complete horizontal sliding-window layout")
    y = F.interpolate(gt[None, None].float(), size=(h, w), mode="nearest-exact")[0, 0].long()
    y = F.pad(y, (0, max(0, crop - w), 0, crop - h), value=ignore)
    edges = [0] + [(a + b + crop + 1) // 2 for a, b in zip(starts, starts[1:])] + [w]
    masks = torch.stack([y[:, j:j + crop] for j in starts])
    for i, j in enumerate(starts):
        masks[i, :, :edges[i] - j] = ignore
        masks[i, :, edges[i + 1] - j:] = ignore
    return masks


class MaskPrototypes:
    """Use compact, zero-based OVSS class IDs. Ignore is outside [0, C)."""

    def __init__(self, num_classes, dim=768, device="cpu", *, crop=448, patch=14,
                 ignore=255, chunk=16, eps=1e-10):
        if (min(num_classes, dim, crop, patch, chunk, eps) <= 0 or crop % patch
                or 0 <= ignore < num_classes):
            raise ValueError("Invalid dimensions, ignore label or pooling settings")
        self.crop, self.patch, self.ignore, self.chunk, self.eps = crop, patch, ignore, chunk, eps
        self.sums = torch.zeros(num_classes, dim, device=device, dtype=torch.float32)
        self.area = torch.zeros(num_classes, device=device, dtype=torch.long)
        self.count = torch.zeros_like(self.area)
        self.invalid = torch.zeros_like(self.area)

    @torch.inference_mode()
    def update(self, patches, gt, starts, hw):
        c, d = self.sums.shape
        dev = self.sums.device
        if patches.shape != (len(starts), (self.crop // self.patch)**2, d):
            raise ValueError("Patch shape does not match the crop geometry")
        gt = torch.as_tensor(gt, device=dev)
        if gt.is_floating_point() or gt.is_complex():
            raise ValueError("Expected integer segmentation labels")
        masks = owned_masks(gt, starts, hw, crop=self.crop, ignore=self.ignore)
        ids = masks.unique()
        ids = ids[ids != self.ignore]
        if not len(ids):
            return
        if ((ids < 0) | (ids >= c)).any():
            raise ValueError("Use remapped GT class IDs")
        with torch.autocast(device_type=dev.type, enabled=False):
            x = patches.to(dev, torch.float32).reshape(-1, d)
            if not torch.isfinite(x).all():
                raise ValueError("Non-finite patch tokens")
            for group in ids.split(self.chunk):
                binary = masks[None] == group[:, None, None, None]
                weights = F.avg_pool2d(binary.float(), self.patch, self.patch).flatten(1)
                mass = weights.sum(1)
                region = (weights @ x) / mass[:, None]
                norm = region.norm(dim=1)
                ok = torch.isfinite(norm) & (norm > self.eps)
                unit = torch.where(ok[:, None], region / norm.clamp_min(self.eps)[:, None], 0.)
                self.sums[group] += unit
                self.count[group] += ok.long()
                self.invalid[group] += (~ok).long()
                self.area[group] += (weights * (self.patch**2)).round().long().sum(1)

    @torch.inference_mode()
    def compute(self):
        """Use only visual_prototypes[valid]. Zeros are placeholders, never scores."""
        mean = self.sums / self.count.clamp_min(1)[:, None]
        norm = mean.norm(dim=1)
        valid = (self.count > 0) & torch.isfinite(norm) & (norm > self.eps)
        visual = torch.where(valid[:, None], mean / norm.clamp_min(self.eps)[:, None], 0.)
        return dict(visual_prototypes=visual, valid=valid, num_images=self.count.clone(),
                    mask_area=self.area.clone(), patch_weight=self.area.double() / self.patch**2,
                    invalid_regions=self.invalid.clone(), missing=self.area == 0,
                    invalid_class=(self.area > 0) & ~valid)


VISUAL = "dinov2_vitb14_reg_448"
TEXT = ("mpnet", "clip_vitl14", "distilroberta")
CACHE = "outputs/prototypes"
SOURCE = "outputs/ah_consensusalign_multiview/e2_t3"


def output_path(path):
    path = Path(path).expanduser().resolve()
    if Path("outputs").resolve() not in path.parents:
        raise ValueError(f"Use a directory under outputs/: {path}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dataset(benchmark):
    from ovss.attention_consensus.e2_t3_fast.__main__ import config
    from ovss.common import resolve_classes
    path = config(benchmark)
    cfg = read(path)
    return cfg, resolve_classes(cfg, path)


def cache_dir(cache_root, benchmark, limit=0):
    if not benchmark or Path(benchmark).name != benchmark or benchmark in (".", "..") or limit < 0:
        raise ValueError("Invalid benchmark or image limit")
    root = output_path(cache_root)
    return root / (f"smoke_{limit}" if limit else "") / benchmark


def check_classes(folder, classes):
    path = folder / "classes.json"
    if path.exists() and read(path) != classes:
        raise ValueError(f"Class IDs changed. Select a separate cache root: {path}")
    if not path.exists():
        save(path, classes)


def prepare_text_prototypes(benchmark, text_root=SOURCE+"/text", *, cache_root=CACHE,
                            text_encoders=TEXT, rebuild=False):
    """Import the original OVSS text tensors without changing their values."""
    from ovss.attention_consensus.e2_t3.encoders import MODELS
    from ovss.attention_consensus.e2_t3_fast.ovss import prototypes
    _, classes = dataset(benchmark)
    base = cache_dir(cache_root, benchmark)
    folder = base / "text"
    check_classes(base, classes)
    source = Path(text_root).expanduser() / benchmark
    names = tuple(text_encoders)
    if not names or not set(names) <= set(MODELS):
        raise ValueError(f"Select existing E2-T3 text encoders from {list(MODELS)}")
    # Fast loader checks class names, encoder identity and dimensions.
    tensors = prototypes(source, classes) if set(names) == set(MODELS) else {}
    manifest = folder / "metadata.json"
    meta = read(manifest) if manifest.exists() else {}
    for name in names:
        src, dst = source / (name+".pt"), folder / (name+".pt")
        info = read(Path(str(src)+".meta.json"))
        if info.get("classes") != classes or info.get("model_name") != MODELS[name]:
            raise ValueError(f"Incompatible text metadata: {src}")
        x = tensors[name] if name in tensors else torch.load(src, map_location="cpu", weights_only=True)
        if x.shape != (len(classes), 768) or not x.is_floating_point():
            raise ValueError(f"Bad text shape or dtype: {src}")
        fingerprint = hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        spec = dict(model=MODELS[name], classes=classes, dtype=str(x.dtype), tensor_sha256=fingerprint,
                    invalid_ids=(~valid_rows(x)).nonzero().flatten().tolist())
        prev = meta.get(name, {})
        if dst.exists() and not rebuild:
            if prev.get("spec") != spec or prev.get("sha256") != digest(dst):
                raise ValueError(f"Text cache differs from source or is corrupt: {dst}. Use a new cache root.")
            continue
        save(dst, x)
        meta[name] = dict(spec=spec, source=str(src.resolve()), source_metadata=info, sha256=digest(dst))
        save(manifest, meta)
    return folder


def valid_rows(x):
    return torch.isfinite(x).all(1) & (x.float().norm(dim=1) > 1e-10)


@torch.inference_mode()
def prepare_visual_prototypes(benchmark, *, device="cuda:0", data_root="data", cache_root=CACHE,
                              limit=0, batch=4, chunk=16, rebuild=False, encoder_factory=None,
                              weights_id="facebookresearch/dinov2:dinov2_vitb14_reg:pretrained"):
    from tqdm import tqdm
    from ovss.dino_backend import DINOv2Reg
    from ovss.attention_consensus.e2_t3_fast.ovss import files, samples, windows
    cfg, classes = dataset(benchmark)
    base = cache_dir(cache_root, benchmark, limit)
    check_classes(base, classes)
    folder = base / "visual" / VISUAL
    out, metadata = folder / "visual_prototypes.pt", folder / "prototype_metadata.json"
    pairs = files(SimpleNamespace(data=Path(data_root).expanduser(), limit=limit), cfg)
    h = hashlib.sha256()
    for pair in pairs:
        for path in pair:
            st = path.stat()
            h.update(f"{path.absolute()}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    weights_file = Path(torch.hub.get_dir())/"checkpoints"/"dinov2_vitb14_reg4_pretrain.pth"
    def weight_signature():
        if weights_file.is_file():
            return digest(weights_file)
        return None
    spec = dict(protocol=1, encoder=VISUAL, weights_id=weights_id, weights_sha256=weight_signature(),
                classes=classes, config=cfg,
                samples_sha256=h.hexdigest(), images=len(pairs), limit=limit,
                crop=448, stride=224, max_width=2048, patch=14, resize_gt="nearest-exact",
                owner="nearest_window_center_left_tie", reduction="image_balanced_l2",
                amp=torch.device(device).type=="cuda", accumulation="float32")
    if out.exists() and not rebuild:
        info = read(metadata)
        if info["spec"] != spec or info["sha256"] != digest(out):
            raise ValueError(f"Visual cache protocol or data changed: {out}. Use --rebuild or another cache root.")
        print("reuse", out)
        return out
    encoder = encoder_factory() if encoder_factory else DINOv2Reg(device, model_name="dinov2_vitb14_reg")
    if spec["weights_sha256"] is None:
        spec["weights_sha256"] = weight_signature()
    pool = MaskPrototypes(len(classes), device=device, ignore=int(cfg.get("ignore_index", 255)), chunk=chunk)
    for im, gt in tqdm(samples(pairs, cfg, len(classes), True), total=len(pairs), desc=benchmark):
        crops, starts, hw = windows(im)
        x = torch.cat([encoder.encode(b, need_attention=False)[0] for b in crops.to(device).split(batch)])
        pool.update(x, gt, starts, hw)
        del x
    result = {k: v.cpu() for k,v in pool.compute().items()}
    save(out, result)
    save(metadata, dict(spec=spec, sha256=digest(out),
                        **{k:v.tolist() for k,v in result.items() if k != "visual_prototypes"}))
    print("prepared", out, "valid", int(result["valid"].sum()), "/", len(classes))
    return out


def load_prototypes(benchmark, visual_encoder=VISUAL, text_encoders=TEXT, *, cache_root=CACHE,
                    limit=0, device="cpu", class_ids=None):
    """Load without DINO, dataset access, or checkpoint. Return V, T, metadata."""
    from ._matrix import ids_tensor
    base = cache_dir(cache_root, benchmark)
    visual = cache_dir(cache_root, benchmark, limit)
    classes = read(base/"classes.json")
    if classes != read(visual/"classes.json"):
        raise ValueError("Visual/text class order mismatch")
    folder = visual/"visual"/visual_encoder
    path = folder/"visual_prototypes.pt"
    info = read(folder/"prototype_metadata.json")
    spec = info["spec"]
    if (classes != spec["classes"] or spec["encoder"] != visual_encoder or spec["limit"] != limit
            or digest(path) != info["sha256"]):
        raise ValueError(f"Invalid visual cache: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    v = data["visual_prototypes"]
    if v.ndim != 2 or len(v) != len(classes):
        raise ValueError("Incompatible visual prototype shape")
    valid = data["valid"] & valid_rows(v)
    texts, hashes, invalid_text = {}, {}, {}
    tm = read(base/"text"/"metadata.json")
    for name in text_encoders:
        path = base/"text"/(name+".pt")
        meta = tm[name]
        if meta["spec"]["classes"] != classes or digest(path) != meta["sha256"]:
            raise ValueError(f"Invalid text cache: {path}")
        x = torch.load(path, map_location="cpu", weights_only=True)
        if x.ndim != 2 or len(x) != len(classes):
            raise ValueError(f"Invalid text dimensions: {path}")
        ok = valid_rows(x)
        invalid_text[name] = (~ok).nonzero().flatten().tolist()
        valid &= ok
        texts[name], hashes[name] = x, meta["sha256"]
    if not texts:
        raise ValueError("Select at least one text encoder")
    ids = valid.nonzero().flatten()
    if class_ids is not None:
        ids = ids_tensor(class_ids, len(class_ids))
        if (ids < 0).any() or (ids >= len(classes)).any() or not valid[ids].all():
            raise ValueError("Requested comparison set contains invalid prototypes")
    if len(ids) < 2:
        raise ValueError(f"{benchmark}: fewer than two valid classes. Increase --max-images or check masks.")
    metadata = dict(benchmark=benchmark, class_ids=ids.tolist(), classes=classes,
                    excluded_ids=sorted(set(range(len(classes))) - set(ids.tolist())),
                    invalid_text_ids=invalid_text, visual_sha256=info["sha256"], text_sha256=hashes,
                    limit=limit, visual_encoder=visual_encoder, images=spec["images"],
                    **{k:x.tolist() for k,x in data.items() if k != "visual_prototypes"})
    return v[ids].to(device), {k:x[ids].float().to(device) for k,x in texts.items()}, metadata


if __name__ == "__main__":
    import sys
    from .__main__ import main
    main(["prepare", *sys.argv[1:]])
