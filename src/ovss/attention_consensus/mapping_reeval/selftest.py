"""Small CPU checks. No models, datasets or CUDA needed."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import HISDScorer, DenseScorer, Scorer, predict
from .metrics import patch_targets, Dense
from ..e2_v2_t3.dense_mapping import upsample


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)

    @torch.inference_mode()
    def test_maps(self):
        x = torch.randn(2, 11, 768)
        proto = {t: torch.randn(7, 768) for t in range(3)}
        mx = torch.randn(12, 1, 768)
        my = torch.randn(3, 1, 768)
        for heads, scale in [(5, 1.0), (12, 1.0), (5, 0.5)]:
            w = torch.eye(768)[torch.randperm(768)] * scale
            model = NS(
                state={"vision": {"order": range(heads)}, "text": {"order": list(proto)}},
                interface=lambda h, t: NS(mean_x=mx[h], mean_y=my[t], weight=w),
            )
            ref = DenseScorer(model, proto, "cpu").score(x)
            sc = HISDScorer(model, proto, "cpu") if heads == 5 else Scorer(model, proto, "cpu", "fast")
            torch.testing.assert_close(sc.score(x), ref, atol=1e-5, rtol=0.0)
            self.assertEqual(sc.mode, "fast" if scale == 1 else "reference")

    def test_dual_merge(self):
        starts = [0, 224, 257]
        x, y = (torch.randn(3, 5, g, g) for g in (32, 28))

        def up(z):
            return upsample(z.flatten(2).transpose(1, 2), z.shape[-1])

        fused = (up(x) + up(y)) * 0.5
        full = torch.zeros(5, 448, 705)
        count = torch.zeros(1, 448, 705)
        for j, v in zip(starts, fused):
            full[:, :, j : j + 448] += v
            count[:, :, j : j + 448] += 1
        ref = F.interpolate(
            (full / count)[None, :, :411], (175, 289), mode="bilinear", align_corners=False
        )
        grid, lab = predict(x, y, None, starts, (411, 705), (175, 289), 2)
        np.testing.assert_array_equal(lab, ref[0].argmax(0).numpy())
        wanted = (x + F.interpolate(y, (32, 32), mode="bilinear", align_corners=False)) * 0.5
        torch.testing.assert_close(grid, wanted)

    def test_dense(self):
        gt = np.zeros((448, 672), np.uint8)
        gt[:, 336:] = 1
        gt[:14, :14] = 255
        idx, y, n = patch_targets(gt, [0, 224], gt.shape, 3)
        self.assertEqual((len(idx), n), (1535, 1536))
        for scores, value in [(np.eye(3)[y], 0.0), (np.ones((len(y), 3)), 0.5)]:
            d = Dense()
            d.add(scores, y, n)
            for k in ("p2t_foscttm", "t2p_ranking_error", "within_image_p2t_foscttm"):
                self.assertEqual(d.result()[k], value)


if __name__ == "__main__":
    unittest.main()
