"""Extend verified existing E2-T3 manifests; preserve index and all text specs."""
import argparse
from pathlib import Path
from consensusalign.data import read_manifest, read_tensor
from ..common import read_index, resolve_index_path, sha256_file, validate_manifest_identity, write_json, read_json
from ..extraction.build_manifest import feature_meta, relative
from ..e2_t3.encoders import MODELS
from .dinov3_backend import MODEL, FEATURE_TYPE

from .protocol import V2,V3


def build(base_path, heads_dir, out_dir):
    base=read_manifest(base_path)
    index_path=resolve_index_path(base_path,base)
    index=read_index(index_path); ids=index['image_ids']; sha=sha256_file(index_path)
    validate_manifest_identity(base_path,base)
    if set(base['vision'])!=set(V2) or set(base['text'])!=set(MODELS):
        raise ValueError('Expected original E2-T3 manifest with 12 DINOv2 and 3 text views')
    if base.get('layout')!='paired-corpus' or base.get('image_index_sha256')!=sha:
        raise ValueError('Invalid E2-T3 index/protocol')
    cids=[[int(i) for i in row['caption_ids']] for row in index['images']]
    def check(path, shape):
        meta=feature_meta(path,ids,sha)
        if meta.get('image_index_sha256')!=sha or tuple(read_tensor(path).shape)!=shape:
            raise ValueError(f'Wrong feature shape/index: {path}')
        return meta
    for name in V2:
        m=check(Path(base['vision'][name]['path']),(len(ids),768))
        if m.get('model_name')!='dinov2_vitb14_reg' or m.get('image_size')!=448 or m.get('view')!=f'attention_head_{name[-2:]}':
            raise ValueError(f'Wrong DINOv2 cache: {name}')
    for name, model in MODELS.items():
        m=check(Path(base['text'][name]['path']),(len(ids),5,768))
        if m.get('model_name')!=model or [[int(i) for i in r] for r in m.get('caption_ids',[])]!=cids:
            raise ValueError(f'Wrong text cache: {name}')
    v3={}; identity=None
    for i,name in enumerate(V3):
        path=heads_dir/f'head{i:02d}.pt'; m=check(path,(len(ids),768))
        if (m.get('model_name'),m.get('feature_type'),m.get('image_size'),m.get('num_heads'),m.get('patch_grid'),m.get('view'))!=(MODEL,FEATURE_TYPE,448,12,[28,28],f'attention_head_{i:02d}'):
            raise ValueError(f'Wrong DINOv3 cache: {path}')
        ident={k:m.get(k) for k in ('source_commit','checkpoint_sha256','autocast')}
        if not all(ident.values()) or (identity is not None and identity!=ident): raise ValueError('Mixed DINOv3 source/weights')
        identity=ident; v3[name]={'path':str(path.resolve())}
    def rel(specs):
        return {name:dict(spec,path=relative(Path(spec['path']),out_dir)) for name,spec in specs.items()}
    for name,vision in [('joint',{**base['vision'],**v3}),('v3',v3)]:
        manifest=dict(base,experiment=f'e2_v2_t3_{name}',row_index=relative(index_path,out_dir),
                      vision=rel(vision),text=rel(base['text']),dinov3_identity=identity)
        manifest['protocol']=dict(base.get('protocol',{}),num_pairs=0,anchors=None,visual_encoders=list(vision))
        target=out_dir/f'{name}.json'
        if target.exists() and read_json(target)!=manifest:
            raise ValueError(f'Refusing to replace manifest {target}; choose a new MANIFEST_ROOT and OUT_ROOT')
        if not target.exists(): write_json(target,manifest)
        validate_manifest_identity(target,read_manifest(target))
        print('Validated',target,len(vision),'visual views')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base-manifest','heads-dir','out-dir'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); build(a.base_manifest,a.heads_dir,a.out_dir)
