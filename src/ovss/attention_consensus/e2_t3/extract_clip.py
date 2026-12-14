"""Extract [N,5,768] with resume and the original E2 metadata convention."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import torch
from tqdm import tqdm
from ..common import atomic_torch_save, read_index, read_json, sha256_file, write_json
from .encoders import CLIPText, MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-index', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-images', type=int, default=16)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.batch_images < 1:
        p.error('batch-images must be positive')
    index = read_index(a.image_index)
    rows, ids = index['images'], index['image_ids']
    if any(len(r.get('captions', [])) != 5 or len(r.get('caption_ids', [])) != 5 for r in rows):
        raise ValueError('Expected five captions and IDs per row')
    cids = [r['caption_ids'] for r in rows]
    meta_path = Path(str(a.out) + '.meta.json')
    shards = a.out.with_name(a.out.stem + '.shards')
    config = dict(image_index_sha256=sha256_file(a.image_index), model_name=MODELS['clip_vitl14'],
                  max_length=77, pooling='CLIP EOS + learned text projection', normalization='L2 per caption',
                  batch_images=a.batch_images, storage_dtype='float16')
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if a.overwrite:
        a.out.unlink(missing_ok=True); meta_path.unlink(missing_ok=True)
        shutil.rmtree(shards, ignore_errors=True)
    if a.out.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta.get('config_hash') != key or meta.get('image_ids') != ids or meta.get('caption_ids') != cids:
            raise ValueError('Stale CLIP cache; choose new output or --overwrite')
        x = torch.load(a.out, map_location='cpu', weights_only=True)
        if tuple(x.shape) != (len(rows), 5, 768) or not torch.isfinite(x).all():
            raise ValueError('Invalid cached CLIP tensor')
        shutil.rmtree(shards, ignore_errors=True)
        print('Verified CLIP cache:', a.out); return
    if meta_path.exists() and not a.out.exists():
        raise ValueError('Orphaned metadata; use --overwrite')
    shards.mkdir(parents=True, exist_ok=True)
    # A fixed shard partition is part of the cache identity.
    config_path = shards / 'config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Incompatible shard settings; use --overwrite')
    if not config_path.exists():
        write_json(config_path, config)
    encoder = None
    paths = []
    for start in tqdm(range(0, len(rows), a.batch_images), desc='CLIP captions'):
        stop = min(len(rows), start + a.batch_images)
        path = shards / f'{start:09d}_{stop:09d}.pt'; paths.append(path)
        if path.exists():
            obj = torch.load(path, map_location='cpu', weights_only=True)
            if obj['key'] != key or tuple(obj['x'].shape) != (stop-start, 5, 768):
                raise ValueError(f'Bad shard: {path}')
            continue
        if encoder is None:
            encoder = CLIPText(a.device)
        x = encoder.encode([c for r in rows[start:stop] for c in r['captions']]).reshape(stop-start,5,768).half()
        atomic_torch_save(dict(key=key,x=x), path)
    x = torch.cat([torch.load(path, map_location='cpu', weights_only=True)['x'] for path in paths])
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite CLIP embeddings')
    atomic_torch_save(x, a.out)
    write_json(meta_path, dict(**config, config_hash=key, feature_shape=list(x.shape), dtype=str(x.dtype),
                              image_ids=ids, caption_ids=cids, num_images=len(rows), caption_count_per_image=5,
                              image_index=str(a.image_index.resolve()), row_order='exact order of image_index'))
    shutil.rmtree(shards)
    print('Saved', a.out, tuple(x.shape))

if __name__ == '__main__':
    main()
