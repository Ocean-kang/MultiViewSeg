import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import head_cluster as hc

try:
    import torch
except ImportError:
    torch = None


class TestStep20(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(7).normal(size=(11, 12, 31)).astype(np.float32)
        self.p = hc.fit(self.x, seed=7, batch=3)

    def test_exact_cost(self):
        d = np.asarray(self.p["distance"])
        def score(c):
            return d[:, list(c)].min(axis=1).sum()
        self.assertAlmostEqual(score(self.p["centers"]),
                               min(map(score, itertools.combinations(range(12), 5))))
        np.testing.assert_array_equal(np.bincount(self.p["labels"]),
                                      np.bincount(self.p["random_labels"]))
        self.assertEqual(self.p["random_labels"], hc.fit(self.x, 7)["random_labels"])

    def test_known_groups(self):
        groups = np.repeat(np.arange(5), [3, 3, 2, 2, 2])
        x = np.eye(5, dtype=np.float32)[groups][None]
        p = hc.fit(x)
        self.assertEqual(p["centers"], [0, 3, 6, 8, 10])
        for mode in ("global_mean", "instance_medoid", "instance_mean_aligned"):
            stats = {}
            np.testing.assert_allclose(hc.transform(x, p, mode, stats=stats)[0], np.eye(5))
            self.assertAlmostEqual(stats["representation_error"], 0)
            self.assertAlmostEqual(stats["effective_rank"], 5, places=5)
            self.assertAlmostEqual(stats["silhouette"], 1)

    def test_all_modes(self):
        original = self.x.copy()
        for mode in hc.GLOBAL + hc.INSTANCE:
            stats = {}
            y = hc.transform(self.x, self.p, mode, batch=4, stats=stats)
            self.assertEqual(y.shape, (11, 5, 31))
            np.testing.assert_allclose(y, hc.transform(self.x, self.p, mode, batch=1), atol=2e-6)
            np.testing.assert_array_equal(np.sum(stats["slot_head_counts"], axis=0), [11]*12)
            if "mean" in mode:
                np.testing.assert_allclose(np.linalg.norm(y, axis=-1), 1, atol=1e-6)
            json.dumps(stats, allow_nan=False)
        np.testing.assert_array_equal(hc.transform(self.x, self.p, "global_medoid"),
                                      self.x[:, self.p["centers"]])
        np.testing.assert_array_equal(self.x, original)

    def test_frozen_plan(self):
        x = self.x[0:1]
        before = json.dumps(self.p)
        y = hc.transform(x, self.p)
        unit = x / np.linalg.norm(x, axis=2, keepdims=True)
        for j in range(5):
            v = unit[0, np.asarray(self.p["labels"]) == j].mean(0)
            np.testing.assert_allclose(y[0, j], v/np.linalg.norm(v), atol=1e-6)
        self.assertEqual(before, json.dumps(self.p))

    def test_assignment_and_ties(self):
        ref = np.array(self.p["labels"])
        np.testing.assert_array_equal(hc._align(np.array([2, 3, 0, 4, 1])[ref][None], ref), ref[None])
        x = np.ones_like(self.x)
        p = hc.fit(x)
        self.assertEqual(len(set(p["labels"])), 5)
        for m in hc.GLOBAL + hc.INSTANCE:
            self.assertTrue(np.isfinite(hc.transform(x, p, m, stats={})).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            hc.fit(self.x[:, :11])
        for a in [0, np.nan, np.inf]:
            self.x[0, 0] = a
            with self.assertRaises(ValueError):
                hc.fit(self.x)

    @unittest.skipIf(torch is None, "PyTorch optional for .npy")
    def test_torch_cache(self):
        x = torch.from_numpy(self.x).bfloat16()
        y = hc.transform(x, hc.fit(x), "global_mean")
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_allclose(y.float().numpy(), hc.transform(x.float().numpy(), hc.fit(x)), atol=.003)

    def test_step18_adapter(self):
        from step18_adapter import make_views
        x = np.random.default_rng(9).normal(size=(10,12,768)).astype(np.float32)
        with tempfile.TemporaryDirectory() as root:
            args = (x[:7], x[7:], range(7), range(8,16))
            a, b = make_views(*args, "global_mean", root)
            np.testing.assert_allclose(np.concatenate([a,b]), hc.transform(x, hc.fit(x[:7])), atol=1e-6)
            with self.assertRaises(ValueError):
                make_views(*args, "global_medoid", root)
            with self.assertRaises(ValueError):
                make_views(x[:7], None, range(7), range(6,10), "global_mean", root)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.random.default_rng(2).normal(size=(7,12,768)).astype(np.float32)
            np.save(root/"x.npy", x)
            np.save(root/"v.npy", np.arange(7))
            np.save(root/"t.npy", np.arange(6, 13))
            cmd = [sys.executable, "-B", str(Path(__file__).resolve().with_name("prepare.py")),
                   "--heads", "x.npy", "--batch", "3"]
            def run(*args):
                return subprocess.run(cmd+list(args), cwd=root, capture_output=True, text=True)
            args = ["--out","train","--train-visual-only","--visual-ids","v.npy","--text-ids","t.npy"]
            self.assertIn("shared IDs", run(*args).stderr)
            np.save(root/"t.npy", np.arange(8,15))
            r = run(*args)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((root/"train/DONE").exists())
            self.assertNotEqual(run(*args).returncode, 0)
            np.save(root/"x.npy", x[:2])
            r = run("--out","val","--plan","train/plan.json")
            self.assertEqual(r.returncode, 0, r.stderr)
            for mode in hc.GLOBAL:
                np.testing.assert_allclose(np.load(root/f"val/{mode}.npy"),
                                           np.load(root/f"train/{mode}.npy")[:2], atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
