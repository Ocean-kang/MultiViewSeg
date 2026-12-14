"""Reuse the E2 head cache; register three [N,5,768] text tensors."""
import argparse
from pathlib import Path
from consensusalign.data import read_manifest, read_tensor
from ..common import read_index, sha256_file, validate_manifest_identity, write_json
from ..extraction.build_manifest import feature_meta, relative
from .encoders import MODELS


def build(index_path, heads_dir, text_paths, out):
    index = read_index(index_path)
    ids, sha = index['image_ids'], sha256_file(index_path)
    cids = [[int(i) for i in r['caption_ids']] for r in index['images']]
    vision = {f'dinov2_b_head{i:02d}': heads_dir / f'head{i:02d}.pt' for i in range(12)}
    for path in vision.values():
        feature_meta(path, ids, sha)
        if tuple(read_tensor(path).shape) != (len(ids),768):
            raise ValueError(f'Bad head shape: {path}')
    for name, path in text_paths.items():
        meta = feature_meta(path, ids, sha)
        if meta.get('model_name') != MODELS[name] or meta.get('image_index_sha256') != sha:
            raise ValueError(f'Wrong encoder/index: {path}')
        if [[int(i) for i in row] for row in meta.get('caption_ids', [])] != cids:
            raise ValueError(f'Wrong caption IDs/order: {path}')
        if tuple(read_tensor(path).shape) != (len(ids),5,768):
            raise ValueError(f'Expected [N,5,768]: {path}')
    manifest = dict(layout='paired-corpus', task='alignment', experiment='e2_t3',
                    row_index=relative(index_path, out.parent), image_index_sha256=sha,
                    vision={k:{'path':relative(v,out.parent)} for k,v in vision.items()},
                    text={k:{'path':relative(text_paths[k],out.parent)} for k in MODELS},
                    protocol=dict(num_pairs=0, caption_reduction='upstream normalize, mean five, normalize',
                                  text_encoders=MODELS, unpaired_split='original fitting_data'))
    write_json(out, manifest)
    validate_manifest_identity(out, read_manifest(out))
    print('Validated manifest:', out, '12 visual, 3 text views')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('image-index','heads-dir','mpnet','clip','distilroberta','out'):
        p.add_argument('--'+arg, required=True, type=Path)
    a=p.parse_args()
    build(a.image_index,a.heads_dir,dict(mpnet=a.mpnet,clip_vitl14=a.clip,distilroberta=a.distilroberta),a.out)

if __name__=='__main__': main()
