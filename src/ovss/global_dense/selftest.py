"""CPU tests without data downloads or fitting."""
import unittest
import numpy as np
from .metrics import patch_targets, Dense


class TestDense(unittest.TestCase):
    def test_miou(self):
        from ovss.evaluate import update_confusion
        from ovss.attention_consensus.e2_t3_fast.ovss import metrics
        conf = np.zeros((3,4),dtype=np.int64)
        update_confusion(conf,np.array([0,0,1,255]),np.array([0,1,1,2]),255)
        update_confusion(conf,np.array([1,1]),np.array([1,1]),255)
        result = metrics(conf,["a","b","c"])
        self.assertAlmostEqual(result["mIoU"],62.5)
        self.assertIsNone(result["class_iou"]["c"])

    def test_purity(self):
        gt = np.zeros((448,448),dtype=int)
        gt[:14,:14] = 255
        gt[:11,:14] = 1
        gt[11,:3] = 1
        gt[:14,14:28] = 255
        gt[:11,14:28] = 1
        gt[11,14:16] = 1
        idx,y,n = patch_targets(gt,[0],gt.shape,2)
        self.assertEqual(n,1024)
        self.assertEqual(len(y),1023)
        self.assertEqual(y[0],1)
        self.assertNotIn(1,idx)

    def test_overlap_padding(self):
        gt = np.ones((224,672),dtype=int)
        ids, y, n = patch_targets(gt,[0,224],gt.shape,2)
        self.assertEqual(len(ids),16*48)
        self.assertEqual(n,len(y))
        self.assertTrue((y==1).all())
        self.assertEqual(len(set((i%1024//32,i%32+16*(i//1024)) for i in ids)),len(y))

    def test_rank(self):
        rng = np.random.default_rng(22)
        d = Dense()
        all_, loc, t = [],[],[]
        def error(a,b):
            return float(a>b)+.5*float(a==b)
        for size in [1,5,13,19]:
            y = rng.integers(0,4,size)
            s = rng.integers(0,4,(size,6))
            d.add(s,y,size)
            labels = np.unique(y)
            for row,c in zip(s,y):
                all_.append(np.mean([error(row[j],row[c]) for j in range(6) if j!=c]))
                if len(labels)>1:
                    loc.append(np.mean([error(row[j],row[c]) for j in labels if j!=c]))
            if len(labels)>1:
                for c in labels:
                    t.append(np.mean([error(a,b) for a in s[y!=c,c] for b in s[y==c,c]]))
        stats = d.result()
        for name,expected in zip(("p2t_foscttm","within_image_p2t_foscttm","t2p_ranking_error"),(all_,loc,t)):
            self.assertAlmostEqual(stats[name],float(np.mean(expected)))

    def test_empty_and_ties(self):
        d = Dense()
        d.add(np.empty((0,4)),np.array([],int),3)
        self.assertIsNone(d.result()["p2t_foscttm"])
        d.add(np.ones((3,4)),np.array([2,2,2]),3)
        self.assertIsNone(d.result()["t2p_ranking_error"])
        d.add(np.ones((3,4)),np.array([2,2,3]),3)
        for name in ("p2t_foscttm","within_image_p2t_foscttm","t2p_ranking_error"):
            self.assertEqual(d.result()[name],.5)


if __name__ == "__main__":
    unittest.main()
