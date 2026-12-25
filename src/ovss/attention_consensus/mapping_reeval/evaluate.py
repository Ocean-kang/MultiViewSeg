"""Single-pass, shared features. GT enters only patch selection and metrics."""

import numpy as np
import torch
from tqdm import tqdm

from consensusalign._wp.linalg import center_and_normalize
from ovss.evaluate import update_confusion
from ..e2_t3_fast import ovss as fast
from ..e2_t3_fast.scorer import Scorer
from ..e2_t3_hisd.dense_mapping import DenseScorer
from ..e2_v2_t3.dense_mapping import equal_fusion
from .metrics import Dense, patch_targets
from .mappings import METHODS, needed


class HISDScorer(DenseScorer):
    """Variable-head counterpart of Step23's fixed 12-head orthogonal fast path."""

    def __init__(self, model, proto, device):
        super().__init__(model, proto, device)
        self.error = None
        self.means = torch.stack([m[0].reshape(1, -1) for m in self.maps[::3]])
        w = torch.stack([m[1] for m in self.maps])
        gram = w @ w.transpose(1, 2)
        self.orth = float(
            (gram - torch.eye(768, device=device)).flatten(1).norm(dim=1).max() / 768**0.5
        )
        self.mode = "fast" if self.orth <= 1e-4 else "reference"
        if self.mode == "fast":
            q = torch.stack([m[2] for m in self.maps])
            p = q @ w.transpose(1, 2)
            self.bank = p.reshape(len(self.means), 3, -1, 768).mean(1).transpose(1, 2).contiguous()

    def score(self, x):
        if self.mode == "reference":
            return super().score(x)
        z = center_and_normalize(x.float().reshape(1, -1, 768), self.means)
        result = torch.bmm(z, self.bank).mean(0).reshape(*x.shape[:2], -1)
        if self.error is None:
            ref = super().score(x)
            self.error = float((result - ref).abs().max())
            if not self.error <= 1e-4:
                print("HISD fast check failed, using original HISD scorer", self.error)
                self.mode = "reference"
                return ref
        return result


def predict(v2, v3, crops, starts, hw, original, chunk):
    # Fast merge_logits calls its optional hook once per 448px class chunk.
    # Add the native V3 branch exactly here, before overlap averaging. PAMR is off.
    fuse = None
    dense = v2
    if v3 is not None:
        dense = equal_fusion([v2, fast.resize(v3, (32, 32))])
        parts = iter(v3.split(chunk, dim=1))

        def fuse(unused, v2_part):
            return equal_fusion([v2_part, fast.resize(next(parts), (448, 448))])

    pred = fast.merge_logits(v2, crops, starts, hw, original, chunk, fuse, None)
    return dense, pred


@torch.inference_mode()
def evaluate(a, ds, cfg, classes, proto, pairs, models, encoders, methods):
    n = len(classes)
    ignore = int(cfg.get("ignore_index", 255))
    scorers = {}
    for b in needed(methods):
        scorers[b] = (
            HISDScorer(models[b], proto, a.device)
            if b in ("min", "max")
            else Scorer(models[b], proto, a.device, "fast")
        )
    conf = {m: np.zeros((n, n + 1), dtype=np.int64) for m in methods}
    dense = {m: Dense() for m in methods}
    for im, gt in tqdm(fast.samples(pairs, cfg, n, True), total=len(pairs), desc=ds):
        crops, starts, hw = fast.windows(im)
        crops = crops.to(a.device)
        idx, y, centers = patch_targets(gt, starts, hw, n, ignore)
        index = torch.as_tensor(idx, device=a.device)
        scores = {}
        for name, grid in (("v2", 32), ("v3", 28)):
            branches = [b for b in scorers if b.endswith("v3") == (name == "v3")]
            if not branches:
                continue
            x = torch.cat(
                [
                    encoders[name].encode(batch, need_attention=False)[0]
                    for batch in crops.split(a.batch)
                ]
            )
            if x.shape != (len(starts), grid * grid, 768):
                raise ValueError(f"Bad patch shape: {name} {x.shape}")
            for b in branches:
                z = scorers[b].score(x)
                scores[b] = z.transpose(1, 2).reshape(len(starts), n, grid, grid)
        if not torch.stack([torch.isfinite(s).all() for s in scores.values()]).all():
            raise ValueError("Non-finite patch scores")
        for m in methods:
            keys = METHODS[m]
            second = scores[keys[1]] if len(keys) == 2 else None
            grid_scores, pred = predict(scores[keys[0]], second, crops, starts, hw, gt.shape, a.chunk)
            update_confusion(conf[m], gt, pred, ignore)
            selected = grid_scores.permute(0, 2, 3, 1).reshape(-1, n).index_select(0, index)
            dense[m].add(selected.cpu().numpy(), y, centers)

    def diagnostic(s):
        return dict(mode=s.mode, orth_error=s.orth, fast_check_error=s.error)

    return {
        m: dict(
            **fast.metrics(conf[m], classes),
            **dense[m].result(),
            scorers={b: diagnostic(scorers[b]) for b in METHODS[m]},
        )
        for m in methods
    }
