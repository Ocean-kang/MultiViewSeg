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
from .dense_mapping import make_predictor
from .encoders import MODELS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('model','text-dir','dataset-config','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--crop-batch-size',type=int,default=4)
    p.add_argument('--max-images',type=int,default=0)
    a=p.parse_args()
    cfg=read_json(a.dataset_config); classes=resolve_classes(cfg,a.dataset_config); n=len(classes)
    prototypes={}
    for name,model in MODELS.items():
        path=a.text_dir/f'{name}.pt'; meta=read_json(str(path)+'.meta.json')
        if meta.get('classes')!=classes or meta.get('model_name')!=model:
            raise ValueError(f'Wrong prototype model/classes: {path}')
        prototypes[name]=torch.load(path,map_location='cpu',weights_only=True)
        if tuple(prototypes[name].shape)!=(n,768): raise ValueError(f'Bad shape: {path}')
    predictor=make_predictor(a.model,prototypes,a.device)
    image_dir=resolve_data_path(a.data_root,cfg['image_dir']); mask_dir=resolve_data_path(a.data_root,cfg['mask_dir'])
    split=resolve_data_path(a.data_root,cfg.get('split_file'))
    ie,me=cfg.get('image_ext','.jpg'),cfg.get('mask_ext','.png')
    stems=load_split(split,image_dir,ie)
    if a.max_images: stems=stems[:a.max_images]
    if not stems: raise ValueError('Empty dataset')
    conf=np.zeros((n,n+1),dtype=np.int64); start=time.time()
    for stem in tqdm(stems,desc=cfg.get('name','OVSS')):
        with Image.open(image_dir/f'{stem}{ie}') as im:
            scores=predictor.predict_image(im.convert('RGB'),attention_weight=0,crop_batch_size=a.crop_batch_size)
        with Image.open(mask_dir/f'{stem}{me}') as im:
            gt=remap_mask(np.asarray(im),cfg,n)
        if gt.shape!=tuple(scores.shape[-2:]): raise ValueError(f'GT/pred size mismatch: {stem}')
        update_confusion(conf,gt,scores.argmax(0).cpu().numpy().astype(np.int64),int(cfg.get('ignore_index',255)))
    tp=np.diag(conf[:,:n]).astype(float); ga=conf.sum(1); pa=conf[:,:n].sum(0); union=ga+pa-tp
    iou=np.divide(tp,union,out=np.full(n,np.nan),where=union>0)
    if not np.isfinite(iou).any(): raise ValueError('No evaluable pixels')
    result=dict(dataset=cfg.get('name',a.dataset_config.stem),num_images=len(stems),num_classes=n,
                mIoU=float(np.nanmean(iou)*100),pixel_accuracy=float(tp.sum()/ga.sum()*100),
                class_iou={c:None if np.isnan(v) else float(v*100) for c,v in zip(classes,iou)},
                readout='dense',fusion='equal_mean_of_36_native_scores',native_maps=36,
                text_encoders=MODELS,vision_heads=predictor.scorer.head_names,attention_weight=0,
                attention_cleaning='disabled',PAMR='disabled',dataset_config=str(a.dataset_config),
                elapsed_seconds=time.time()-start,confusion_matrix_with_oos_column=conf.tolist())
    a.out.parent.mkdir(parents=True,exist_ok=True); write_json(a.out,result)
    print('mIoU:',result['mIoU'],'saved:',a.out)

if __name__=='__main__': main()
