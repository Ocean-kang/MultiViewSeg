"""Only change the fitting corpus, never the E2-T3 features or solver."""
from __future__ import annotations

import math
import torch


def select_rows(n, seed, mode='full', overlap_ratio=1.0):
    """One shared permutation per modality; independent order across modalities.

    Half arms hold the visual membership fixed for each seed. Overlap is
    measured on image/scenario membership, not exposed to the aligner.
    """
    if n < 4 or mode not in ('full', 'half'):
        raise ValueError('Need >=4 rows and full/half mode')
    if not math.isfinite(overlap_ratio) or not 0 <= overlap_ratio <= 1:
        raise ValueError('overlap-ratio must be in [0, 1]')
    if mode == 'full' and overlap_ratio != 1:
        raise ValueError('Full/full requires overlap-ratio=1')
    def perm(size, offset):
        return torch.randperm(size, generator=torch.Generator().manual_seed(int(seed) + offset))
    if mode == 'full':
        v = t = torch.arange(n)
    else:
        k = n // 2
        order = perm(n, 0)  # same visual membership as original E2-T3
        v, other = order[:k], order[k:]
        m = round(k * overlap_ratio)
        t = torch.cat((v[perm(k, 101)[:m]], other[perm(len(other), 102)[:k-m]]))
    v = v[perm(len(v), 201)]
    t = t[perm(len(t), 202)]
    # Audit only: do not hand indices, IDs, or true pairings to the model.
    intersection = len(set(v.tolist()) & set(t.tolist()))
    expected = n if mode == 'full' else round((n // 2) * overlap_ratio)
    if (v.unique().numel() != len(v) or t.unique().numel() != len(t)
            or intersection != expected):
        raise RuntimeError('Invalid corpus protocol')
    report = dict(seed=int(seed), num_pairs=0, vision_train_images=len(v),
                  text_train_images=len(t), intersection=intersection,
                  overlap_ratio=intersection/min(len(v), len(t)),
                  requested_overlap_ratio=float(overlap_ratio),
                  source_images=n, split_protocol=mode,
                  independent_modality_order=True)
    return v, t, report


def fitting_data_overlap(manifest, n, seed, mode, overlap_ratio, expected_images):
    from consensusalign.data import load_features
    if manifest.get('layout') != 'paired-corpus' or manifest.get('experiment') != 'e2_t3':
        raise ValueError('Use the original E2-T3 source manifest (paired-corpus storage, not paired fitting)')
    if set(manifest['vision']) != {f'dinov2_b_head{i:02d}' for i in range(12)} or set(manifest['text']) != {'mpnet','clip_vitl14','distilroberta'}:
        raise ValueError('Expected unchanged E2-T3 12 heads / 3 text encoders')
    if n != expected_images:
        raise ValueError(f'Expected {expected_images} source images; got {n}. Verify full COCO14 train index.')
    v, t, report = select_rows(n, seed, mode, overlap_ratio)
    data = {mod: {name: load_features(spec, idx) for name, spec in manifest[mod].items()}
            for mod, idx in [('vision', v), ('text', t)]}
    for mod, idx in [('vision', v), ('text', t)]:
        if any(x.shape != (len(idx), 768) for x in data[mod].values()):
            raise ValueError(f'Unexpected reduced {mod} view shape')
    # Only tensors and aggregate audit counts leave the protocol function.
    return data, report
