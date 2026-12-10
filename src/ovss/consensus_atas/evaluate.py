"""Reuse OVSS sliding-window geometry and segmentation metric helpers."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from ovss.inference import OVSSPredictor
from ovss.evaluate import load_split, remap_mask, update_confusion
from ovss.common import read_json, write_json, resolve_classes, resolve_data_path
from .models import NativeProjection, Adapter, load_backbone, restore_backbone, features
from .train import common, load_map, spec


def load_student(a):
    mapping=load_map(a)
    ck=torch.load(a.model,map_location='cpu',weights_only=True)
    if ck['spec']!=spec(a): raise ValueError('Checkpoint and CA mapping/encoder settings differ')
    backbone=load_backbone(a.device,a.hub_repo,a.model_name).eval().requires_grad_(False)
    restore_backbone(backbone,ck['backbone'])
    adapter=Adapter(mapping.weight.shape[0],ck['hidden'],ck['adapter_on']).to(a.device).eval()
    adapter.load_state_dict(ck['adapter']); adapter.requires_grad_(False)
    return mapping,backbone,adapter,ck


class ATASPredictor(OVSSPredictor):
    def __init__(self,a):
        self.device=torch.device(a.device)
        self.mapping,self.backbone,self.adapter,self.ck=load_student(a)
        text=torch.load(a.text_features,map_location='cpu',weights_only=True)
        if not isinstance(text,torch.Tensor) or text.ndim!=2 or text.shape[1]!=self.mapping.weight.shape[1]:
            raise ValueError('Unexpected text feature shape')
        self.text=self.mapping.text(text.to(self.device))
        self.num_classes=len(text)
        self.amp=a.amp

    @torch.inference_mode()
    def score_crops(self,crop_batch,attention_weight):
        if attention_weight: raise ValueError('CA-ATAS dense readout only')
        with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16 if self.amp=='bf16' else torch.float16,enabled=self.amp!='off'):
            _,p=features(self.backbone,crop_batch)
            p=self.adapter(p)
        q=self.mapping.visual(p)
        scores=q @ self.text.T
        h,w=crop_batch.shape[-2]//14,crop_batch.shape[-1]//14
        if h*w!=scores.shape[1]: raise ValueError('Unexpected DINO grid')
        return F.interpolate(scores.transpose(1,2).reshape(-1,self.num_classes,h,w),size=crop_batch.shape[-2:],mode='bilinear',align_corners=False).float()


def main():
    p=argparse.ArgumentParser(); common(p)
    p.add_argument('--model',type=Path,required=True); p.add_argument('--text-features',type=Path,required=True)
    p.add_argument('--dataset-config',type=Path,required=True); p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,required=True); p.add_argument('--crop-batch-size',type=int,default=4)
    p.add_argument('--max-images',type=int,default=0); p.add_argument('--save-predictions',type=Path)
    p.add_argument('--amp',choices=['off','fp16','bf16'],default='off')
    p.add_argument('--pamr',type=int,choices=[0,1],default=0)
    p.add_argument('--pamr-module',help='Import path to an existing Talk2DINO PAMR module, e.g. package.pamr')
    a=p.parse_args()
    pamr=None
    if a.pamr:
        if not a.pamr_module: p.error('--pamr 1 requires --pamr-module pointing to your existing PAMR implementation')
        import importlib
        pamr=importlib.import_module(a.pamr_module).PAMR(num_iter=10,dilations=[1,2,4,8,12,24]).to(a.device).eval()
    cfg=read_json(a.dataset_config); classes=resolve_classes(cfg,a.dataset_config)
    meta=Path(str(a.text_features)+'.meta.json')
    if not meta.exists() or read_json(meta).get('classes')!=classes: raise ValueError('Text class order metadata missing/mismatched; run ovss.encode_text')
    pred=ATASPredictor(a)
    if len(classes)!=pred.num_classes: raise ValueError('Class count mismatch')
    idir=resolve_data_path(a.data_root,cfg['image_dir']); mdir=resolve_data_path(a.data_root,cfg['mask_dir'])
    ie,me=cfg.get('image_ext','.jpg'),cfg.get('mask_ext','.png')
    stems=load_split(resolve_data_path(a.data_root,cfg.get('split_file')),idir,ie)
    if a.max_images: stems=stems[:a.max_images]
    if not stems: raise ValueError('No evaluation images')
    if a.save_predictions: a.save_predictions.mkdir(parents=True,exist_ok=True)
    C=len(classes); confusion=np.zeros((C,C+1),dtype=np.int64); started=time.time()
    for stem in tqdm(stems,desc=cfg.get('name','OVSS')):
        with Image.open(idir/f'{stem}{ie}') as im:
            im=im.convert('RGB'); scores=pred.predict_image(im,attention_weight=0.,crop_batch_size=a.crop_batch_size)
            if pamr is not None:
                from torchvision.transforms.functional import to_tensor
                # Optional external implementation; logits -> probability maps, RGB guidance.
                with torch.no_grad(): scores=pamr(to_tensor(im)[None].to(a.device),scores.softmax(0)[None].to(a.device))[0].cpu()
        with Image.open(mdir/f'{stem}{me}') as mask: gt=remap_mask(np.asarray(mask),cfg,C)
        if gt.shape!=tuple(scores.shape[-2:]): raise ValueError(f'GT/prediction mismatch: {stem}')
        label=scores.argmax(0).cpu().numpy().astype(np.int64)
        update_confusion(confusion,gt,label,int(cfg.get('ignore_index',255)))
        if a.save_predictions: Image.fromarray(label.astype(np.uint8)).save(a.save_predictions/f'{stem}.png')
    tp=np.diag(confusion[:,:C]).astype(float); gt=confusion.sum(1); union=gt+confusion[:,:C].sum(0)-tp
    iou=np.divide(tp,union,out=np.full(C,np.nan),where=union>0)
    acc=np.divide(tp,gt,out=np.full(C,np.nan),where=gt>0)
    if not gt.sum(): raise ValueError('No valid pixels in evaluation')
    result={'dataset':cfg.get('name',a.dataset_config.stem),'num_images':len(stems),'num_classes':C,'mIoU':float(np.nanmean(iou)*100),
            'pixel_accuracy':float(tp.sum()/gt.sum()*100),'mean_accuracy':float(np.nanmean(acc)*100),
            'class_iou':{k:None if np.isnan(v) else float(v*100) for k,v in zip(classes,iou)},
            'confusion_matrix_with_oos_column':confusion.tolist(),'arm':pred.ck['arm'],'control':pred.ck['control'],'spec':pred.ck['spec'],
            'readout':'dense','PAMR':bool(a.pamr),'pamr_module':a.pamr_module,'amp':a.amp,'elapsed_seconds':time.time()-started}
    write_json(a.out,result); print(f"mIoU={result['mIoU']:.3f}; saved={a.out}")

if __name__=='__main__': main()
