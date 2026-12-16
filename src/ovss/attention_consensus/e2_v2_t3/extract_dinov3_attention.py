"""Extract only the 12 new DINOv3 views, using the original E2 image transform."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ..common import atomic_torch_save, read_index, read_json, sha256_file, write_json
from ..extraction.extract_dino_attention import IndexedImages
from .dinov3_backend import DINOv3, source_identity, HEADS, DIM


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('image-index','image-root','out-dir'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0'); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.batch_size<1 or a.workers<0: raise ValueError('Invalid batch/worker count')
    index=read_index(a.image_index); ids=index['image_ids']; n=len(ids)
    source=source_identity(); identity=source[2]
    config=dict(identity,image_index_sha256=sha256_file(a.image_index),batch_size=a.batch_size,
                prefix_tokens_excluded_from_attention=True,transform='original E2 IndexedImages')
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    paths=[a.out_dir/f'head{h:02d}.pt' for h in range(HEADS)]
    def meta_path(path): return Path(str(path)+'.meta.json')
    def verified(path,h):
        if not path.exists() or not meta_path(path).exists(): return False
        m=read_json(meta_path(path))
        if m.get('config_hash')!=digest or m.get('image_ids')!=ids or m.get('view')!=f'attention_head_{h:02d}':
            raise ValueError(f'Incompatible existing cache: {path}; choose new VISUAL_ROOT or remove only that cache deliberately')
        if tuple(torch.load(path,map_location='cpu',weights_only=True,mmap=True).shape)!=(n,DIM):
            raise ValueError(f'Invalid cache shape: {path}')
        return True
    done=[verified(path,h) for h,path in enumerate(paths)]
    shards=a.out_dir/'.shards'; shards.mkdir(exist_ok=True)
    plan=shards/'config.json'
    if plan.exists() and read_json(plan)!=config: raise ValueError('Incompatible shard cache; choose a new output directory')
    if not plan.exists(): write_json(plan,config)
    if all(done):
        shutil.rmtree(shards); print('Verified complete DINOv3 cache:',a.out_dir); return
    ds=IndexedImages(index['images'],a.image_root,448)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,
                      pin_memory=a.device.startswith('cuda'),drop_last=False)
    model=None; shard_paths=[]
    for images,indices in tqdm(loader,desc='DINOv3 attention views'):
        start,stop=int(indices[0]),int(indices[-1])+1
        if not torch.equal(indices,torch.arange(start,stop)): raise RuntimeError('Row order changed')
        path=shards/f'{start:09d}_{stop:09d}.pt'; shard_paths.append(path)
        if path.exists():
            v=torch.load(path,map_location='cpu',weights_only=True)
            if (v['hash'],v['start'],v['stop'])!=(digest,start,stop) or tuple(v['features'].shape)!=(stop-start,HEADS,DIM):
                raise ValueError(f'Stale shard: {path}')
            continue
        if model is None: model=DINOv3(a.device,source)
        v=model.heads(images).half().cpu()
        if tuple(v.shape)!=(stop-start,HEADS,DIM) or not torch.isfinite(v).all(): raise RuntimeError('Bad head tensor')
        atomic_torch_save(dict(hash=digest,start=start,stop=stop,features=v),path)
    # One full output buffer per head, avoiding 12x repeated shard reads.
    # 1.42 GiB for the train set; deliberately bounded and much smaller than PCA.
    buffers=torch.empty((HEADS,n,DIM),dtype=torch.float16)
    for path in tqdm(shard_paths,desc='Materialize DINOv3 head tensors'):
        v=torch.load(path,map_location='cpu',weights_only=True)
        buffers[:,v['start']:v['stop']]=v['features'].transpose(0,1)
    for h,path in enumerate(paths):
        if done[h]: continue
        # clone prevents torch.save serializing all heads via shared storage.
        atomic_torch_save(buffers[h].clone(),path)
        write_json(meta_path(path),dict(config,config_hash=digest,view=f'attention_head_{h:02d}',
                   feature_shape=[n,DIM],dtype='torch.float16',num_images=n,image_ids=ids,
                   row_order='exact order of image_index',image_index=str(a.image_index.resolve())))
    shutil.rmtree(shards); print('Saved 12 DINOv3 views:',a.out_dir)

if __name__=='__main__': main()
