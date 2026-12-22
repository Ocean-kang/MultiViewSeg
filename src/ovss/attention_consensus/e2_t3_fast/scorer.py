"""Only fuse 768-D orthogonal native mappings. Keep the original scorer as oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from consensusalign._wp.linalg import center_and_normalize
from ..e2_t3.dense_mapping import DenseScorer


class Scorer(DenseScorer):
    @torch.inference_mode()
    def __init__(self, model, prototypes, device, mode):
        super().__init__(model, prototypes, device)
        self.mode = mode
        self.checked = False
        self.error = self.orth = None
        self.means = torch.stack([m[0].reshape(1, -1) for m in self.maps[::3]])
        if mode == "reference":
            return
        self.weights = torch.stack([w for _, w, _ in self.maps])
        self.q = torch.stack([q for _, _, q in self.maps])
        if not all(torch.isfinite(x).all() for x in (self.means, self.weights, self.q)):
            raise ValueError("Non-finite E2-T3 parameters")
        # Reuse stacked storage in the reference implementation too.
        self.maps = [(self.means[i//3], w, q) for i, (w, q)
                     in enumerate(zip(self.weights, self.q))]
        if mode == "fast":
            d = self.weights.shape[-1]
            eye = torch.eye(d, device=device)
            gram = torch.bmm(self.weights, self.weights.transpose(1, 2))
            self.orth = (gram.sub_(eye).flatten(1).norm(dim=1).max() / d**.5).item()
            if self.orth > 1e-4:
                self.mode = "exact"
                print(f"Using exact native scores (orthogonality error {self.orth:.3g})")
            else:
                # [36,C,D] -> [12,C,D]. Do not renormalize the fused prototypes.
                p = torch.bmm(self.q, self.weights.transpose(1, 2))
                self.bank = p.reshape(12, 3, -1, d).mean(1).transpose(1, 2).contiguous()

    def _exact(self, centered):
        # Each head has three native maps. Bound temporary storage to one head.
        total = 0.
        for h, z in enumerate(centered):
            part = slice(3*h, 3*h+3)
            v = torch.bmm(z.expand(3, -1, -1), self.weights[part])
            values = torch.bmm(F.normalize(v, dim=-1), self.q[part].transpose(1, 2))
            for v in values:
                total = total + v
        return total / 36

    @torch.inference_mode()
    def score(self, patches, verify=False):
        if self.mode == "reference":
            return super().score(patches)
        b, n, d = patches.shape
        z = center_and_normalize(patches.float().reshape(1, -1, d), self.means)
        if self.mode == "fast":
            scores = torch.bmm(z, self.bank).mean(0)
        else:
            scores = self._exact(z)
        result = scores.reshape(b, n, -1)
        if verify or not self.checked:
            ref = super().score(patches)
            diff = (result - ref).abs().max().item()
            if not diff <= 1e-4 and self.mode == "fast":
                print(f"Prototype check failed ({diff:.3g}), switching to exact")
                self.mode = "exact"
                result = self._exact(z).reshape_as(ref)
                diff = (result - ref).abs().max().item()
            if not diff <= 1e-4:
                raise RuntimeError(f"Patch scores differ from reference by {diff}")
            self.checked = True
            self.error = max(self.error or 0., diff)
        return result
