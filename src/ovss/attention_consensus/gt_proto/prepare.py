"""Mask supervision ends at the prototype bank. No caption or image indexes."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from ovss.common import resolve_classes, resolve_data_path
from ovss.dino_backend import DINOv2Reg
from ovss.inference import IMAGENET_MEAN, IMAGENET_STD
from ..common import read_json, write_json, atomic_torch_save
from ..e2_t3.encoders import MODELS, CLIPText
from ..e2_t3_fast.__main__ import config

SOURCE = "coco_stuff171"
TEMPLATES = ["{}", "a {}", "A photo of a {}", "a photo of {}", "the object is a {}",
             "a close-up photo of {}", "a cropped photo of {}", "a photo of the large {}",
             "a photo of the small {}", "a low-resolution photo of {}", "a rendering of {}",
             "a drawing of {}", "art of {}", "{} in a video game"]


def names(ds):
    path = config(ds)
    return resolve_classes(read_json(path), path)


def paths(data):
    cfg = read_json(config(SOURCE))
    val = [resolve_data_path(data, cfg[key]) for key in ("image_dir", "mask_dir")]
    train = [Path(os.getenv(env, str(d.with_name("train2017")))).expanduser()
             for env, d in zip(("TRAIN_IMAGES", "TRAIN_MASKS"), val)]
    for tr, va in zip(train, val):
        if tr.resolve() == va.resolve() or tr.name.lower().startswith("val"):
            raise ValueError(f"Refusing validation path as training data: {tr}")
        if not tr.is_dir():
            raise FileNotFoundError(f"Need COCO-Stuff train2017 directory: {tr}")
    return train, val


def pairs(data):
    (images, masks), (val, _) = paths(data)
    jpg = sorted(images.glob("*.jpg"))
    if not jpg:
        raise ValueError(f"No train2017 *.jpg in {images}")
    ids = {p.stem for p in val.glob("*.jpg")}
    if any(p.stem in ids for p in jpg):
        raise ValueError("COCO train and val image IDs overlap")
    suffix = os.getenv("MASK_SUFFIX", "_labelTrainIds.png")
    if suffix not in ("_labelTrainIds.png", ".png"):
        raise ValueError("MASK_SUFFIX must be _labelTrainIds.png or .png")
    items = [(p, masks/(p.stem+suffix)) for p in jpg]
    missing = next((p for _, p in items if not p.is_file()), None)
    if missing:
        raise FileNotFoundError(f"{missing} missing. See README for raw COCO-Stuff PNG options.")
    return items


def labels(mask, tau, fmt):
    # Official COCO-Stuff 0..181 has 11 unused thing slots. Preserve 255.
    if mask.shape != (448, 448) or mask.dtype.kind not in "ui":
        raise ValueError("Expected single-channel integer semantic PNG")
    if fmt == "raw182":
        valid = np.delete(np.arange(182), [11,25,28,29,44,65,67,68,70,82,90])
        lut = np.full(256, -1, dtype=np.int32)
        lut[valid], lut[255] = np.arange(171), 255
        if mask.min() < 0 or mask.max() > 255:
            raise ValueError("Expected raw zero-based COCO-Stuff IDs")
        mask = lut[mask]
    elif fmt != "train171":
        raise ValueError("Use MASK_FORMAT=train171 or raw182")
    if ((mask != 255) & ((mask < 0) | (mask >= 171))).any():
        raise ValueError("Unexpected semantic IDs. Check MASK_FORMAT and mask source")
    # All 196 pixels contribute to the denominator, including void.
    blocks = mask.reshape(32,14,32,14).transpose(0,2,1,3).reshape(1024,196)
    bins = np.bincount((blocks + 256*np.arange(1024)[:,None]).ravel(),
                       minlength=1024*256).reshape(1024,256)[:, :171]
    c = bins.argmax(1)
    return np.where(bins[np.arange(1024), c] >= tau*196, c, -1).astype(np.int64)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, items, tau, fmt):
        self.items, self.tau, self.fmt = items, tau, fmt

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        with Image.open(ip) as im, Image.open(mp) as m:
            if im.size != m.size:
                raise ValueError(f"Mask dimensions mismatch: {mp}")
            x = im.convert("RGB").resize((448,448), Image.Resampling.BICUBIC)
            mask = np.asarray(m.resize((448,448), Image.Resampling.NEAREST))
        return TF.normalize(TF.to_tensor(x), IMAGENET_MEAN, IMAGENET_STD), labels(mask, self.tau, self.fmt)


class Bank:
    """Full sums plus uniform bounded reservoirs, via independent random keys."""
    def __init__(self, n, dim, capacity, device):
        self.rng = np.random.default_rng(2501)
        self.count = np.zeros(n, dtype=np.int64)
        self.sums = torch.zeros(n, dim, device=device)
        self.keys = np.full((n, capacity), -1.)
        self.pool = torch.zeros(n, capacity, dim, dtype=torch.float16)

    def add(self, patches, y):
        y = y.reshape(-1).numpy()
        ix = np.flatnonzero(y >= 0)
        if not len(ix):
            return
        ix = ix[np.argsort(y[ix])]
        ids, counts = np.unique(y[ix], return_counts=True)
        self.count[ids] += counts
        dev = patches.device
        x = F.normalize(patches.flatten(0,1)[torch.as_tensor(ix, device=dev)].float(), dim=1)
        self.sums.index_add_(0, torch.as_tensor(y[ix], device=dev), x)
        take, dest = [], []
        offset = 0
        for c, size in zip(ids, counts):
            keys = self.keys[c]
            new = self.rng.random(size)
            if self.count[c] <= len(keys):
                slots = np.arange(self.count[c]-size,self.count[c])
                keys[slots] = new
                take.extend(offset + np.arange(size))
                dest.extend(c*len(keys) + slots)
            elif new.max() > keys.min():
                allkeys = np.concatenate((keys,new))
                keep = np.argpartition(allkeys, size)[size:]
                slots = np.setdiff1d(np.arange(len(keys)), keep[keep < len(keys)], assume_unique=True)
                src = keep[keep >= len(keys)] - len(keys)
                keys[slots] = new[src]
                take.extend(offset + src)
                dest.extend(c*len(keys) + slots)
            offset += size
        if take:
            self.pool.flatten(0,1).index_copy_(0, torch.tensor(dest,dtype=torch.long),
                x[torch.tensor(take,device=dev,dtype=torch.long)].half().cpu())


@torch.inference_mode()
def extract(a, items):
    ds = TrainSet(items, a.tau, a.fmt)
    loader = torch.utils.data.DataLoader(ds, batch_size=int(os.getenv("BATCH_IMAGES","16")),
                num_workers=int(os.getenv("WORKERS","4")), pin_memory=a.device.type=="cuda")
    model = DINOv2Reg(a.device)
    bank = Bank(171,768,a.cap,a.device)
    for images, y in tqdm(loader, desc="train2017 GT patches"):
        p, _ = model.encode(images, need_attention=False)
        if p.shape[1:] != (1024,768):
            raise ValueError("Expected 32x32 DINOv2-B/14 patches")
        bank.add(p,y)
    classes = names(SOURCE)
    missing = [c for c,n in zip(classes,bank.count) if not n]
    write_json(a.root/"counts.json", dict(images=len(ds), tau=a.tau, missing=missing,
               valid_patches=dict(zip(classes,bank.count.tolist()))))
    if missing:
        raise ValueError(f"No pure training patches for {missing}. Check data and TAU in a new RUN.")
    v = F.normalize(bank.sums.cpu(),dim=1)
    if not torch.isfinite(v).all() or (v.norm(dim=1)<.99).any():
        raise ValueError("Non-finite or zero visual prototypes")
    atomic_torch_save(bank.pool, a.root/"pool.pt")
    atomic_torch_save(dict(mean=v, count=torch.from_numpy(bank.count)), a.root/"visual.pt")


def encode_model(name, device):
    if name == "clip_vitl14":
        return CLIPText(device).encode
    from transformers import AutoModel, AutoTokenizer
    from ovss.encode_text import mean_pool
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModel.from_pretrained(MODELS[name]).eval().to(device)
    def encode(texts):
        z = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        return F.normalize(mean_pool(model(**z).last_hidden_state, z["attention_mask"]).float(),dim=-1).cpu()
    return encode


@torch.inference_mode()
def text_banks(a):
    for name in a.encoders:
        encode = None
        for ds in dict.fromkeys([SOURCE]+a.datasets):
            classes = names(ds)
            out = a.root/"text"/ds/(name+".pt")
            meta = dict(model_name=MODELS[name],classes=classes,prompt_templates=TEMPLATES)
            if out.exists() and out.with_suffix(".json").exists():
                if read_json(out.with_suffix(".json")) != meta:
                    raise ValueError(f"Stale class cache: {out}. Choose a new RUN.")
                continue
            if encode is None:
                encode = encode_model(name,a.device)
            prompts = [t.format(c) for c in classes for t in TEMPLATES]
            x = torch.cat([encode(prompts[i:i+64]) for i in range(0,len(prompts),64)])
            x = F.normalize(x.reshape(len(classes),14,768).mean(1),dim=-1)
            if not torch.isfinite(x).all() or (x.norm(dim=1)<.99).any():
                raise ValueError(f"Invalid text features: {name}")
            atomic_torch_save(x,out)
            write_json(out.with_suffix(".json"),meta)
            print("Saved",out)
        del encode
