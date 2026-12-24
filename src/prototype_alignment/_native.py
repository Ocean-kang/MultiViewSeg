"""Read train_consensus.py's exported native_mappings, including relocated copies."""
import hashlib
from pathlib import Path
import torch
from .prototypes import read, digest, TEXT


class NativeCollection:
    def __init__(self, folder):
        from consensusalign.core import NativeMap
        folder = Path(folder)
        files = sorted(folder.glob("*__*.pt"))
        if len(files) != 36:
            raise ValueError(f"Expected 36 head__text.pt files in {folder}, got {len(files)}")
        self.maps = {}
        means, seeds = {}, set()
        fingerprint = hashlib.sha256()
        for path in files:
            data = torch.load(path, map_location="cpu", weights_only=True)
            h, e = data["vision"], data["text"]
            if e not in TEXT or path.name != f"{h}__{e}.pt" or (h,e) in self.maps:
                raise ValueError(f"Duplicate or mislabeled native map: {path}")
            seeds.add(int(data["seed"]))
            x, y, w = (data[k] for k in ("mean_x", "mean_y", "weight"))
            if (x.shape not in ((768,), (1,768)) or y.shape not in ((768,), (1,768))
                    or w.shape != (768,768) or not all(t.is_floating_point() and torch.isfinite(t).all()
                                                     for t in (x,y,w))):
                raise ValueError(f"Invalid native shape, type or nonfinite tensor: {path}")
            x, y = x.reshape(1,-1), y.reshape(1,-1)
            for key, value in ((("visual",h),x), (("text",e),y)):
                if not torch.equal(means.setdefault(key,value), value):
                    raise ValueError(f"Inconsistent training mean for {key}: {path}")
            self.maps[h,e] = NativeMap(x, y, w)
            fingerprint.update((path.name + digest(path)).encode())
        order = list(self.maps)
        if (folder/"index.json").exists():
            rows = read(folder/"index.json")["mappings"]
            order = [(row["vision"], row["text"]) for row in rows]
            if len(order) != 36 or set(order) != set(self.maps):
                raise ValueError("Native index and local .pt files differ")
        heads = list(dict.fromkeys(h for h,e in order))
        texts = list(dict.fromkeys(e for h,e in order))
        if len(seeds) != 1 or len(heads) != 12 or set(self.maps) != {(h,e) for h in heads for e in TEXT}:
            raise ValueError("Mixed seeds or incomplete 12 x 3 mapping grid")
        self.sha256 = fingerprint.hexdigest()
        self.state = dict(vision=dict(order=heads), text=dict(order=texts), seed=seeds.pop())

    def interface(self, vision, text):
        return self.maps[vision,text]
