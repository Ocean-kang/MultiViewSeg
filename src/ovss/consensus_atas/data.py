"""Reuse the repository image dataset; optional small offline cache."""
from pathlib import Path
import torch
from torch.utils.data import Dataset


def image_dataset(index, root, image_size, limit, seed, subset=True):
    from ovss.common import read_image_index
    from ovss.extract_dino448 import IndexedImages
    if index:
        rows = read_image_index(index)
    else:
        paths = sorted(Path(root).glob('*.jpg'))
        rows = [{'image_id': p.stem, 'file_name': p.name} for p in paths]
    if not rows or len({str(x['image_id']) for x in rows}) != len(rows):
        raise ValueError('Need unique, nonempty image rows')
    if limit and limit < len(rows):
        ids = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:limit].tolist() if subset else list(range(limit))
        rows = [rows[i] for i in ids]
    return IndexedImages(rows, root, image_size)


class CacheDataset(Dataset):
    def __init__(self, root, expected=None):
        self.root = Path(root)
        self.meta = torch.load(self.root / 'meta.pt', map_location='cpu', weights_only=True)
        if expected and any(self.meta.get(k) != v for k, v in expected.items()):
            raise ValueError('Cache metadata mismatches run settings')
        self.count = self.meta['count']
        if not self.count:
            raise ValueError('Empty cache')

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        item = torch.load(self.root / f'{i:08d}.pt', map_location='cpu', weights_only=True)
        return item['cls'].float(), item['patches'].float()
