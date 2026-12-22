"""Small deterministic CUDA/CPU regression tests. No datasets or downloads."""
from __future__ import annotations


import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from consensusalign.core import ConsensusAlign, NativeMap
from consensusalign._wp.linalg import center_and_normalize as center
from ovss.inference import OVSSPredictor
from ..e2_t3.dense_mapping import DenseScorer
from .alignment import ranks, retrieve, reference, text_data, sorted_retrieval
from .scorer import Scorer
from .ovss import merge_logits, resize, windows


def fake_model():
    d = 768
    eye = torch.eye(d)
    def pool(names):
        return dict(order=names, means={n: torch.randn(1, d)*.01 for n in names},
                    factors={n: eye[torch.randperm(d)] for n in names})
    return ConsensusAlign(dict(vision=pool(list(range(12))), text=pool(["a","b","c"]),
                               bridge=eye[torch.randperm(d)], seed=42))


@torch.inference_mode()
def run(device):
    torch.manual_seed(7)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for tied in (False, True):
        x = F.normalize(torch.randn(23,768), dim=-1)
        raw = torch.randn(23,5,768)
        if tied:
            x[:] = 0
            raw[:] = 0
        raw[3,1] = float("nan")
        pooled, flat, owners = text_data(raw)
        m = NativeMap(torch.zeros(1,768), torch.zeros(1,768), torch.eye(768))
        ref = reference(m, x, pooled, flat, owners, 42)
        xx = F.normalize(center(x,m.mean_x) @ m.weight, dim=-1).to(device)
        got = ranks(xx, center(pooled,m.mean_y).to(device), 42, 7)
        rec, repairs = retrieve(xx, center(flat,m.mean_y).to(device), owners.to(device), 7, 13)
        got.update(rec)
        if sorted_retrieval(xx, center(flat,m.mean_y).to(device), owners.to(device), 7) != rec:
            raise AssertionError("Full ranking differs from streamed retrieval")
        if any(abs(got[k]-v)>1e-10 for k,v in ref.items()):
            raise AssertionError((got, ref))
        print("alignment/retrieval OK, repaired", repairs)
    model = fake_model()
    proto = {n:torch.randn(13,768) for n in model.state["text"]["order"]}
    patches = torch.randn(2,1024,768, device=device)
    original = DenseScorer(model, proto, device).score(patches)
    for mode in ("fast", "exact"):
        sc = Scorer(model, proto, device, mode)
        got = sc.score(patches)
        if sc.mode != mode:
            raise AssertionError(sc.mode)
        torch.testing.assert_close(got, original, atol=1e-5, rtol=0)
        print(mode, "patch max error", sc.error)
    model.state["bridge"] *= .7
    fallback = Scorer(model, proto, device, "fast")
    if fallback.mode != "exact":
        raise AssertionError("No fallback")
    fallback.score(patches)

    class Fixture(OVSSPredictor):
        def score_crops(self, x, attention_weight):
            return resize(low(x), (448,448))

    def low(x):
        return F.avg_pool2d(torch.cat((x, -x, x[:, :1]), 1), 14)

    obj = Fixture.__new__(Fixture)
    obj.device, obj.num_classes = device, 7
    for w,h in ((171,257),(721,321),(850,95)):
        image = Image.fromarray(np.random.default_rng(7).integers(0,256,(h,w,3),dtype=np.uint8))
        crops, starts, hw = windows(image)
        crops = crops.to(device)
        base = obj.predict_image(image, crop_batch_size=2)
        base[0] = .2
        pred = merge_logits(low(crops), crops, starts, hw, (h,w), 3, None, .2)
        agree = (base.argmax(0).numpy()==pred).mean()
        if agree < .9999:
            raise AssertionError(agree)
        print("window", w, h, "agreement", agree)
    print("SELFTEST PASS", device)
