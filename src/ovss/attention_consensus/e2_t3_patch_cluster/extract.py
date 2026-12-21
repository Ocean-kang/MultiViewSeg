"""DINOv2-B/14-reg inference with row-by-row checks against the old feature cache."""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from interface import ROOT


def coco_files(split):
    name = split + "2014"
    base = Path(os.getenv("COCO_ROOT", "data/coco2014"))
    roots = [base, ROOT / "data/coco", ROOT / "data/mscoco2014",
             ROOT / "../Talk2DINO/data/coco2014", ROOT / "../Talking2dino/Talk2DINO/data/coco2014"]
    ann = os.getenv(split.upper() + "_ANN")
    img = os.getenv(split.upper() + "_IMAGES")
    if not ann:
        ann = next((r / "annotations" / f"captions_{name}.json" for r in roots
                    if (r / "annotations" / f"captions_{name}.json").is_file()), None)
    if not ann or not Path(ann).is_file():
        raise FileNotFoundError(f"Set COCO_ROOT or {split.upper()}_ANN to locate captions_{name}.json")
    if not img:
        root = Path(ann).parent.parent
        img = next((p for p in (root/name, root/"images"/name, root/"images"/split)
                    if p.is_dir()), None)
    if not img or not Path(img).is_dir():
        raise FileNotFoundError(f"Set {split.upper()}_IMAGES to the {name} image directory")
    return Path(ann).resolve(), Path(img).resolve()


def load_reference(path):
    x = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(x) or x.ndim != 2 or x.size(1) != 768:
        raise ValueError(f"{path}: expected a plain [N,768] tensor")
    return F.normalize(x.float(), dim=1)


class Images(Dataset):
    def __init__(self, split, n):
        from torchvision import transforms as T
        ann, self.root = coco_files(split)
        with ann.open() as f:
            images = json.load(f)["images"]
        self.names = {int(im["id"]): im["file_name"] for im in images}
        self.ids = sorted(self.names)
        self.order = os.getenv("ORDER", "auto")
        custom = os.getenv(split.upper() + "_IDS")
        if custom:
            raw = Path(custom).read_text().strip()
            data = json.loads(raw) if raw.startswith("[") else raw.split()
            self.ids = [int(i) for i in data]
            self.order = "explicit"
        elif self.order == "json":
            self.ids = list(self.names)
        elif self.order not in ("auto", "sorted"):
            raise ValueError("ORDER should be auto, sorted or json")
        if len(self.ids) != n or len(set(self.ids)) != n or set(self.ids) - set(self.names):
            raise ValueError(f"{split}: {len(self.ids)} image IDs for {n} feature rows. "
                             f"Set {split.upper()}_IDS to an ordered ID list matching the baseline.")
        resize = os.getenv("RESIZE", "square")
        if resize not in ("square", "crop"):
            raise ValueError("RESIZE must be square or crop")
        self.transform = T.Compose([
            T.Resize((448,448) if resize == "square" else 448, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(448), T.ToTensor(),
            T.Normalize((.485,.456,.406), (.229,.224,.225))])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from PIL import Image
        key = self.ids[i]
        with Image.open(self.root / self.names[key]) as im:
            return self.transform(im.convert("RGB")), key


class Encoder:
    def __init__(self, device):
        repo = os.getenv("DINO_REPO")
        local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if not repo and local.is_dir():
            repo = str(local)
        self.device = device
        self.model = torch.hub.load(repo or "facebookresearch/dinov2", "dinov2_vitb14_reg",
                                    source="local" if repo else "github").to(device).eval()
        self.attn = self.model.blocks[-1].attn
        self.qkv = None
        self.attn.qkv.register_forward_hook(self.capture)

    def capture(self, mod, args, result):
        self.qkv = result

    @torch.inference_mode()
    def __call__(self, x):
        self.qkv = None
        patch = self.model.forward_features(x.to(self.device, non_blocking=True))["x_norm_patchtokens"]
        b, n, d = patch.shape
        if (n, d) != (1024, 768) or self.qkv is None or self.qkv.size(1) != n + 5:
            raise ValueError("Expected 1 CLS + 4 registers + 1024 patches from DINOv2-B/14-reg")
        q, k, _ = self.qkv.reshape(b, n+5, 3, 12, 64).permute(2,0,3,1,4).unbind(0)
        att = ((q[:, :, :1] * self.attn.scale) @ k[:, :, 5:].transpose(2,3)).squeeze(2).softmax(-1)
        self.qkv = None
        return patch.float(), att.float()


def similarity(reference, patch, att):
    return F.cosine_similarity((att[:, :1] @ patch).squeeze(1).cpu(), reference)


@torch.inference_mode()
def probe(dataset, reference, encoder):
    indices = torch.linspace(0,len(dataset)-1, min(8,len(dataset))).long()
    candidates = [(dataset.order, dataset.ids)]
    if dataset.order == "auto":
        candidates = [("sorted", dataset.ids)]
        if list(dataset.names) != dataset.ids:
            candidates.append(("json", list(dataset.names)))
    results = []
    for name, ids in candidates:
        dataset.ids = ids
        x = torch.stack([dataset[int(j)][0] for j in indices])
        p, a = encoder(x)
        score = similarity(reference[indices], p, a)
        results.append((score.min().item(), name, ids))
        print(f"probe {name} min head00 cosine={score.min().item():.5f}")
    value, dataset.order, dataset.ids = max(results, key=lambda row: row[0])
    if not (value >= 0.95):
        raise ValueError("Row/preprocessing mismatch. Check DINO weights, RESIZE=square|crop "
                         "and TRAIN_IDS/VAL_IDS. No cache written for this probe.")
    return p, a


def batches(dataset, start, stop, device):
    return DataLoader(torch.utils.data.Subset(dataset, range(start,stop)),
                      batch_size=int(os.getenv("BATCH_SIZE","16")), shuffle=False,
                      num_workers=int(os.getenv("WORKERS","4")), pin_memory=device.startswith("cuda"))
