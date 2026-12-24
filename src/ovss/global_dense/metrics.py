"""Raw patch scores only. No masks are passed to the predictor."""
import numpy as np
from PIL import Image


def patch_targets(gt, starts, hw, classes, ignore=255, purity=.8):
    """Return flat crop-major token indices, corresponding labels, eligible centers."""
    h, w = hw
    if not (0.5 < purity <= 1 and 2 <= classes < 255):
        raise ValueError("Expected 0.5 < purity <= 1 and 2..254 classes")
    raw = np.where((gt >= 0) & (gt < classes) & (gt != ignore), gt, 255)
    mask = np.full((448, max(448, w)), 255, dtype=np.uint8)
    mask[:h, :w] = np.asarray(Image.fromarray(raw.astype(np.uint8)).resize(
        (w, h), resample=Image.Resampling.NEAREST))
    centers = np.arange(32)*14 + 7
    # Half-open intervals. An exact midpoint belongs to the right window.
    edges = [0] + [(x+y+448)/2 for x,y in zip(starts, starts[1:])] + [w]
    idx, patches = [], []
    for k, x in enumerate(starts):
        ok = (centers[:,None] < h) & (x+centers >= edges[k]) & (x+centers < edges[k+1])
        local = np.flatnonzero(ok)
        idx.append(k*1024 + local)
        blocks = mask[:, x:x+448].reshape(32,14,32,14).transpose(0,2,1,3).reshape(1024,196)
        patches.append(blocks[local])
    idx = np.concatenate(idx)
    if not len(idx):
        return idx, idx, 0
    # A class covering >50% must be the median. Count it against the whole 14x14.
    p = np.concatenate(patches)
    labels = np.partition(p, 98, axis=1)[:,98].astype(np.int64)
    keep = (labels < classes) & ((p == labels[:,None]).sum(1) >= purity*196)
    return idx[keep], labels[keep], len(idx)


def rank_sum(s, true):
    # The true column itself contributes one half, subtracted once per row.
    return (np.count_nonzero(s > true) + .5*(np.count_nonzero(s == true)-len(s)))/(s.shape[1]-1)


class Dense:
    def __init__(self):
        self.patches = self.centers = self.intra = self.pairs = 0
        self.all_sum = self.within_sum = self.t2p_sum = 0.
        self.empty = self.single = 0

    def add(self, scores, y, centers):
        self.centers += centers
        if len(y) == 0:
            self.empty += 1
            return
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite patch scores")
        true = scores[np.arange(len(y)), y, None]
        self.patches += len(y)
        self.all_sum += rank_sum(scores, true)
        labels = np.unique(y)
        if len(labels) < 2:
            self.single += 1
            return
        self.intra += len(y)
        self.within_sum += rank_sum(scores[:, labels], true)
        for c in labels:
            pos = scores[y == c, c]
            neg = np.sort(scores[y != c, c])
            lo = np.searchsorted(neg, pos, side="left")
            hi = np.searchsorted(neg, pos, side="right")
            self.t2p_sum += (len(neg)-.5*(lo+hi)).mean()/len(neg)
            self.pairs += 1

    def result(self):
        def ratio(x, n):
            return float(x/n) if n else None
        return dict(p2t_foscttm=ratio(self.all_sum, self.patches),
                    t2p_ranking_error=ratio(self.t2p_sum, self.pairs),
                    within_image_p2t_foscttm=ratio(self.within_sum, self.intra),
                    valid_patches=self.patches, eligible_centers=self.centers,
                    keep_fraction=ratio(self.patches, self.centers),
                    intra_patches=self.intra, image_class_pairs=self.pairs,
                    no_valid_images=self.empty, single_class_images=self.single)
