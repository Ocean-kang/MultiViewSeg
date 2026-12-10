"""Image-only geometry diagnostics and held-out global benchmark."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .train import common, data_args, validate, load_map, amp_context
from .models import features, global_feature, load_backbone
from .data import image_dataset
from .losses import selective_pool, pooling_stats, affinity_loss


def geometry(x):
    x=x.float(); centered=x-x.mean(0)
    # Covariance spectrum from singular values, capped sample count by caller.
    eig=torch.linalg.svdvals(centered).square()/max(1,len(x)-1)
    prob=eig/eig.sum().clamp_min(1e-12)
    return {'mean_norm':x.norm(dim=-1).mean().item(),'feature_mean_norm':x.mean(0).norm().item(),
            'mean_variance':centered.square().mean().item(),'effective_rank':float((-prob*prob.clamp_min(1e-12).log()).sum().exp()),
            'covariance_spectrum':eig.tolist()}


def main():
    p=argparse.ArgumentParser(); common(p); data_args(p)
    p.add_argument('--mode',choices=['geometry','global'],default='geometry'); p.add_argument('--model',type=Path)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--val-manifest',type=Path)
    p.add_argument('--order-verified',action='store_true'); p.add_argument('--text-features',type=Path)
    p.add_argument('--maps-out',type=Path); p.add_argument('--tau-pool',type=float,default=1.)
    a=p.parse_args(); validate(a)
    from ovss.common import write_json
    if not a.image_root: p.error('--image-root required')
    if a.mode=='global' and (not a.order_verified or not a.image_index or not a.val_manifest or a.limit!=0):
        p.error('Global eval requires full --limit 0, row-verified val index and val manifest')
    if a.model:
        from .evaluate import load_student
        mapping,backbone,adapter,ck=load_student(a)
        teacher=load_backbone(a.device,a.hub_repo,a.model_name).eval() if a.mode=='geometry' and ck['backbone'] else backbone
    else:
        mapping=load_map(a); teacher=backbone=load_backbone(a.device,a.hub_repo,a.model_name); adapter=torch.nn.Identity()
    ds=image_dataset(a.image_index,a.image_root,a.image_size,a.limit,a.seed,subset=a.mode!='global')
    loader=DataLoader(ds,batch_size=a.batch_size,num_workers=a.workers,shuffle=False)
    from tqdm import tqdm
    glob=[]; cls=[]; mean=[]; raw=[]; dense=[]; crop=[]; stats=[]; affinity=[]
    text=None
    if a.text_features: text=mapping.text(torch.load(a.text_features,map_location='cpu',weights_only=True).to(a.device))
    with torch.no_grad():
        for imgs,_ in tqdm(loader,desc=a.mode):
            imgs=imgs.to(a.device)
            with amp_context(a): c,p=features(backbone,imgs)
            g=global_feature(c,p,a.pooling); glob.append(g.cpu())
            if a.mode=='global': continue
            with amp_context(a): tc,tp=features(teacher,imgs) if teacher is not backbone else (c,p)
            q=mapping.visual(adapter(p)); z=mapping.visual(global_feature(tc,tp,a.pooling))
            _,w=selective_pool(q,z,a.tau_pool)
            stats.append(pooling_stats(w,q)); affinity.append(affinity_loss(q,tp).item())
            if sum(len(x) for x in raw)<8192:
                raw.append(p[:,::32].reshape(-1,p.shape[-1]).cpu()); dense.append(q[:,::32].reshape(-1,q.shape[-1]).cpu())
            if sum(len(x) for x in cls)<8192:
                cls.append(c.cpu()); mean.append(p.mean(1).cpu())
            # Local image crop independently encoded; this is a feature diagnostic, not retrieval ground truth.
            h=imgs.shape[-1]//2; center=imgs[:,:,h//2:h+h//2,h//2:h+h//2]
            with amp_context(a): cc,_=features(backbone,F.interpolate(center,size=imgs.shape[-2:],mode='bilinear',align_corners=False))
            if sum(len(x) for x in crop)<8192: crop.append(cc.cpu())
            if a.maps_out and len(stats)==1:
                a.maps_out.parent.mkdir(parents=True,exist_ok=True)
                t=F.normalize(tp[0],dim=-1); s=q[0]
                data={'image':imgs[0].cpu(),'weights':w[0].cpu(),'teacher_global_similarity':(mapping.visual(tp[0])@z[0]).cpu(),
                      'teacher_affinity':(t@t.T).cpu(),'student_affinity':(s@s.T).cpu(), 'grid':int(p.shape[1]**.5)}
                data['affinity_difference']=data['student_affinity']-data['teacher_affinity']
                if text is not None: data['patch_text_similarity']=(s@text.T).cpu()
                torch.save(data,a.maps_out)
    if a.mode=='global':
        if not a.order_verified or not a.image_index or not a.val_manifest or a.limit!=0:
            raise ValueError('Global eval requires full --limit 0, row-verified val index and val manifest')
        from consensusalign.data import read_manifest,load_features,read_tensor
        from consensusalign.evaluation import alignment_metrics,retrieval_metrics
        m=read_manifest(a.val_manifest); ts=m['text'][a.text_name]
        images=torch.cat(glob); texts=load_features(ts)
        if len(images)!=len(texts): raise ValueError('Validation row count mismatch')
        # Original metrics operate on CPU tensors and use original paired row order.
        mapping=mapping.cpu(); result=alignment_metrics(mapping,images,texts,seed=a.seed)
        x=read_tensor(ts['path'])
        if x.ndim==3 and x.shape[1]>1:
            valid=torch.isfinite(x).all(-1); owners=torch.arange(len(x))[:,None].expand_as(valid)[valid]; captions=F.normalize(x[valid].float(),dim=-1)
            result['retrieval_protocol']='all finite stored captions per image'
        else:
            owners=torch.arange(len(texts)); captions=texts; result['retrieval_protocol']='one aggregated text embedding per image'
        result.update(retrieval_metrics(mapping,images,captions,owners)); result['num_images']=len(images)
    else:
        mapping=mapping.cpu(); cls,mean,raw,dense,crop=[torch.cat(v)[:8192] for v in (cls,mean,raw,dense,crop)]
        with torch.no_grad():
            result={'raw_cls':geometry(cls),'raw_mean':geometry(mean),'raw_patch':geometry(raw),'mapped_cls':geometry(mapping.visual(cls)),
                    'mapped_mean':geometry(mapping.visual(mean)),'mapped_raw_patch':geometry(mapping.visual(raw)),
                    'mapped_crop_cls':geometry(mapping.visual(crop)),'mapped_student_patch':geometry(dense),
                    'cls_patch_mean_distance':float((F.normalize(cls,dim=-1).mean(0)-F.normalize(raw,dim=-1).mean(0)).norm()),
                    'mapped_affinity_mse':sum(affinity)/len(affinity), 'diagnostic_note':'CLS and crop-CLS mapped with selected native map; potentially out of distribution. Unlabeled margin is not ground-truth separability.', 'pooling':{k:sum(v[k] for v in stats)/len(stats) for k in stats[0]}}
            if text is not None:
                sim=dense @ text.cpu().T; top=sim.topk(2,dim=1).values
                result['unlabeled_text_margin']=float((top[:,0]-top[:,1]).mean())
    write_json(a.out,result); print(f'Saved {a.out}')

if __name__=='__main__': main()
