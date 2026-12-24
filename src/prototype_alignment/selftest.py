"""Run with python -m prototype_alignment.selftest. No downloads."""

import unittest

import torch
import torch.nn.functional as F

from .prototypes import MaskPrototypes, owned_masks
from .evaluate import evaluate_similarity as prototype_metrics


class PrototypeTests(unittest.TestCase):
    def test_identity(self):
        m, _ = prototype_metrics(torch.eye(12), range(12))
        self.assertEqual(m["proto_foscttm"], 0)
        for key in ("v2t_R@1", "t2v_R@1", "MRR", "mnn_acc", "mR"):
            self.assertEqual(m[key], 1)

    def test_constant(self):
        m, rows = prototype_metrics(torch.ones(5, 5), [12, 9, 2, 5, 8])
        self.assertEqual(m["proto_foscttm"], .5)
        self.assertEqual(m["mnn_acc"], 0)
        self.assertEqual(m["v2t_top_tied_queries"], 5)
        self.assertEqual(m["t2v_positive_ties"], 20)
        self.assertEqual([r["v2t_rank"] for r in rows], [5, 4, 1, 2, 3])
        self.assertTrue(all(r["t2v_nearest_id"] == 2 for r in rows))
        self.assertNotIn("v2t_R@5", m)

    def test_synthetic(self):
        s = torch.tensor([[.90, .20, .15, .10], [.30, .75, .80, .20],
                          [.20, .40, .88, .35], [.10, .15, .30, .85]])
        m, rows = prototype_metrics(s, range(4))
        expected = dict(v2t_foscttm=1/12, t2v_foscttm=0, proto_foscttm=1/24,
                        v2t_MRR=.875, t2v_MRR=1, MRR=.9375, mnn_acc=.75, mR=.875)
        expected.update({"v2t_R@1": .75, "t2v_R@1": 1})
        for key, value in expected.items():
            self.assertAlmostEqual(m[key], value)
        self.assertEqual((m, rows), prototype_metrics(s.flip(1), range(4), text_ids=[3, 2, 1, 0]))

    def test_bad_inputs(self):
        for s, ids in [(torch.eye(1), [0]), (torch.eye(2), [4, 4]),
                       (torch.full((2, 2), torch.nan), [0, 1])]:
            with self.assertRaises(ValueError):
                prototype_metrics(s, ids)
        with self.assertRaises(ValueError):
            prototype_metrics(torch.eye(2), [1, 2], text_ids=[2, 3])

    def test_mask_pooling(self):
        # Three active grid positions in the first row, others are padding.
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            p = MaskPrototypes(2, 2, device, crop=42)
            x = torch.zeros(1, 9, 2, device=device)
            x[0, :3] = x.new_tensor([[2, 0], [0, 3], [999, 999]])
            gt = torch.full((14, 42), 255)
            gt[:, :21] = 0
            p.update(x, gt, [0], (14, 42))
            r = p.compute()
            expected = F.normalize((x[0, 0] + .5*x[0, 1]) / 1.5, dim=0)
            torch.testing.assert_close(r["visual_prototypes"][0], expected)
            self.assertEqual(r["mask_area"].tolist(), [294, 0])
            self.assertAlmostEqual(r["patch_weight"][0].item(), 1.5)
            self.assertEqual(r["missing"].tolist(), [False, True])

    def test_overlap_and_image_balance(self):
        # Odd overlap with a non-grid-aligned last start. Column 2 belongs left.
        gt = torch.zeros(3, 5, dtype=torch.long)
        y = owned_masks(gt, [0, 1], (3, 5), crop=4)
        self.assertEqual((y == 0).sum((1, 2)).tolist(), [9, 6])
        p = MaskPrototypes(2, 2, crop=4, patch=2)
        p.update(torch.tensor([1., 0.]).expand(2, 4, 2), gt, [0, 1], (3, 5))
        p.update(torch.tensor([0., 4.]).expand(1, 4, 2), gt[:1, :1], [0], (1, 1))
        p.update(torch.zeros(1, 4, 2), torch.ones(2, 2, dtype=torch.long), [0], (2, 2))
        r = p.compute()
        torch.testing.assert_close(r["visual_prototypes"][0], F.normalize(torch.ones(2), dim=0))
        self.assertEqual(r["num_images"].tolist(), [2, 0])
        self.assertEqual(r["mask_area"].tolist(), [16, 4])
        self.assertEqual(r["invalid_class"].tolist(), [False, True])
        self.assertEqual(r["invalid_regions"].tolist(), [0, 1])


    def test_wrong_mutual_and_independent_metrics(self):
        from . import prototype_foscttm, prototype_retrieval, mnn_accuracy
        s = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
        ids = [7, 2, 9]
        result, rows = prototype_metrics(s, ids)
        self.assertAlmostEqual(result["mnn_acc"], 1/3)
        for f in (prototype_foscttm, prototype_retrieval, mnn_accuracy):
            for k,v in f(s,ids).items():
                self.assertEqual(result[k],v)

    def test_rank_properties(self):
        rng = torch.Generator().manual_seed(22)
        for n in (2, 4, 5, 10, 20, 59, 150, 171):
            ids = (torch.randperm(n,generator=rng)*3+1).tolist()
            s = torch.randint(-2,3,(n,n),generator=rng)
            m,rows = prototype_metrics(s,ids)
            self.assertLessEqual(m["mnn_acc"],min(m["t2v_R@1"],m["v2t_R@1"]))
            for p,a in (("v2t",s),("t2v",s.T)):
                for i,row in enumerate(a.tolist()):
                    order = sorted(range(n),key=lambda j:(-row[j],ids[j]))
                    self.assertEqual(rows[i][p+"_rank"],order.index(i)+1)
                    self.assertEqual(rows[i][p+"_nearest_id"],ids[order[0]])


if __name__ == "__main__":
    unittest.main()
