"""Reuse OVSS data handling and sliding window; replace only score fusion."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ovss.common import read_json, resolve_classes, resolve_data_path, write_json
from ovss.evaluate import load_split, remap_mask, update_confusion
import os
arm = os.environ["SHA_ARM"]
if arm in ("A1", "A3"):
    from .predict import make_predictor
elif arm in ("A0", "A2"):
    from ..e2_t3.dense_mapping import make_predictor
else:
    raise ValueError(arm)
from ..e2_t3.encoders import MODELS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('model','text-dir','dataset-config','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--crop-batch-size',type=int,default=4)
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--pamr',type=int,choices=(0,1),default=0)
    p.add_argument('--background-threshold',type=float,default=None,
                   help='Optional constant background score in native cosine space; background class must be first')
    a=p.parse_args()
    cfg=read_json(a.dataset_config); classes=resolve_classes(cfg,a.dataset_config); n=len(classes)
    prototypes={}
    for name,model in MODELS.items():
        path=a.text_dir/f'{name}.pt'; meta=read_json(str(path)+'.meta.json')
        if meta.get('classes')!=classes or meta.get('model_name')!=model:
            raise ValueError(f'Wrong prototype model/classes: {path}')
        prototypes[name]=torch.load(path,map_location='cpu',weights_only=True)
        if tuple(prototypes[name].shape)!=(n,768): raise ValueError(f'Bad shape: {path}')
    if a.background_threshold is not None:
        if classes[0] != 'background' or not -1 <= a.background_threshold <= 1:
            raise ValueError('Background threshold requires class 0=background and score in [-1,1]')
    predictor=make_predictor(a.model,prototypes,a.device,pamr=bool(a.pamr))
    image_dir=resolve_data_path(a.data_root,cfg['image_dir']); mask_dir=resolve_data_path(a.data_root,cfg['mask_dir'])
    split=resolve_data_path(a.data_root,cfg.get('split_file'))
    ie,me=cfg.get('image_ext','.jpg'),cfg.get('mask_ext','.png')
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f'Missing image or mask directory: {image_dir}, {mask_dir}')
    if cfg.get('recursive',False):
        if split is not None:
            raise ValueError('Recursive datasets must use directory enumeration, not split_file')
        stems=sorted(str(p.relative_to(image_dir))[:-len(ie)]
                     for p in image_dir.rglob(f'*{ie}') if p.is_file())
    else:
        stems=load_split(split,image_dir,ie)
    if a.max_images: stems=stems[:a.max_images]
    if not stems: raise ValueError('Empty dataset')
    for stem in stems:
        if not (image_dir/f'{stem}{ie}').is_file():
            raise FileNotFoundError(image_dir/f'{stem}{ie}')
        if not (mask_dir/f'{stem}{me}').is_file():
            raise FileNotFoundError(mask_dir/f'{stem}{me}')
    conf=np.zeros((n,n+1),dtype=np.int64); start=time.time()
    for stem in tqdm(stems,desc=cfg.get('name','OVSS')):
        with Image.open(image_dir/f'{stem}{ie}') as im:
            scores=predictor.predict_image(im.convert('RGB'),attention_weight=0,crop_batch_size=a.crop_batch_size)
        with Image.open(mask_dir/f'{stem}{me}') as im:
            gt=remap_mask(np.asarray(im),cfg,n)
        if gt.shape!=tuple(scores.shape[-2:]): raise ValueError(f'GT/pred size mismatch: {stem}')
        if a.background_threshold is not None:
            scores[0] = a.background_threshold
        update_confusion(conf,gt,scores.argmax(0).cpu().numpy().astype(np.int64),int(cfg.get('ignore_index',255)))
    tp=np.diag(conf[:,:n]).astype(float); ga=conf.sum(1); pa=conf[:,:n].sum(0); union=ga+pa-tp
    iou=np.divide(tp,union,out=np.full(n,np.nan),where=union>0)
    if not np.isfinite(iou).any(): raise ValueError('No evaluable pixels')
    result=dict(dataset=cfg.get('name',a.dataset_config.stem),num_images=len(stems),num_classes=n,
                mIoU=float(np.nanmean(iou)*100),pixel_accuracy=float(tp.sum()/ga.sum()*100),
                class_iou={c:None if np.isnan(v) else float(v*100) for c,v in zip(classes,iou)},
                arm=arm,checkpoint=str(a.model),training_pool="aWP" if arm in ("A2","A3") else "aP",
                readout="WP" if arm in ("A1","A3") else "P",fusion='equal_mean_of_36_native_scores',native_maps=36,
                text_encoders=MODELS,vision_heads=predictor.scorer.head_names,attention_weight=0,
                attention_cleaning='disabled',PAMR='enabled' if a.pamr else 'disabled',
                pamr_params=dict(num_iter=10,dilations=[1,2,4,8,12,24],class_chunk=30,
                                 location='per_crop_before_sliding_window_merge',score_domain='raw_cosine') if a.pamr else None,
                background_mode=('constant_threshold' if a.background_threshold is not None else
                                 'text_prototype' if classes[0]=='background' else 'none'),
                background_threshold=a.background_threshold,dataset_config=str(a.dataset_config),
                elapsed_seconds=time.time()-start,confusion_matrix_with_oos_column=conf.tolist())
    a.out.parent.mkdir(parents=True,exist_ok=True); write_json(a.out,result)
    print('mIoU:',result['mIoU'],'saved:',a.out)

if __name__=='__main__': main()
