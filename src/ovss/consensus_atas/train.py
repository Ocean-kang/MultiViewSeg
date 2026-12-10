import argparse
import json
import math
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .models import NativeProjection, Adapter, load_backbone, make_student, features, global_feature, trainable_state, restore_backbone
from .losses import contrastive, selective_pool, affinity_loss, pooling_stats
from .data import image_dataset, CacheDataset

# adapter, last blocks, LLD mode, GGD
ARMS = {'00': (False,0,'none',False), '01': (True,0,'none',False),
        '02': (True,0,'mapped',False), '03': (False,1,'none',False),
        '04': (True,1,'none',False), '05': (True,1,'raw',False),
        '06': (True,1,'mapped',False), '07': (True,1,'none',True),
        '08': (True,1,'raw',True), '09': (True,1,'mapped',True)}


def common(p):
    p.add_argument('--ca-model', required=True, type=Path)
    p.add_argument('--vision-name', default='dinov2_b448_reg')
    p.add_argument('--text-name', default='mpnet')
    p.add_argument('--pooling', choices=['mean','cls'], default='mean')
    p.add_argument('--preprocessing', choices=['normalized','legacy'], default='normalized')
    p.add_argument('--hub-repo', default='facebookresearch/dinov2')
    p.add_argument('--model-name', default='dinov2_vitb14_reg')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--confirm-unpaired', action='store_true', required=True,
                   help='Confirm zero anchors, provenance and matching encoder/pooling manually')


def data_args(p):
    p.add_argument('--image-root', type=Path)
    p.add_argument('--image-index', type=Path)
    p.add_argument('--image-size', type=int, default=448)
    p.add_argument('--limit', type=int, default=5000, help='0=all; deterministic image-only subset')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--amp', choices=['off','bf16','fp16'], default='off')


def validate(a):
    if a.pooling == 'cls' and a.vision_name in ('dinov2_b448_reg','dinov2_b'):
        raise ValueError('Known mean-patch map cannot serve as CLS teacher; attach CLS under a new key')
    if hasattr(a,'image_size') and a.image_size != 448:
        raise ValueError('First protocol fixes 448px; use a matching 448px native map')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')


def amp_context(a):
    return torch.autocast(device_type=torch.device(a.device).type,
                          dtype=torch.float16 if a.amp == 'fp16' else torch.bfloat16,
                          enabled=a.amp != 'off')


def load_map(a):
    validate(a)
    return NativeProjection.load(a.ca_model,a.vision_name,a.text_name,a.preprocessing).to(a.device)


def spec(a):
    from ovss.common import sha256_file
    return {'ca_sha256':sha256_file(a.ca_model), 'vision_name':a.vision_name,'text_name':a.text_name,
            'pooling':a.pooling,'preprocessing':a.preprocessing,'hub_repo':a.hub_repo,'model_name':a.model_name}


def save_atomic(payload, path):
    temp = path.with_suffix('.tmp')
    torch.save(payload,temp)
    temp.replace(path)


def cache_identity(a):
    from ovss.common import sha256_file
    return {'hub_repo':a.hub_repo,'model_name':a.model_name,'image_size':a.image_size,
            'seed':a.seed,'limit':a.limit,'amp':a.amp,
            'image_root':str(a.image_root.resolve()) if a.image_root else None,
            'image_index_sha256':sha256_file(a.image_index) if a.image_index else None}


def cache_main(a):
    validate(a)
    if not a.image_root: raise ValueError('--image-root required')
    ds=image_dataset(a.image_index,a.image_root,a.image_size,a.limit,a.seed)
    if a.out.exists() and any(a.out.iterdir()): raise FileExistsError('Cache directory must be empty')
    a.out.mkdir(parents=True,exist_ok=True)
    backbone=load_backbone(a.device,a.hub_repo,a.model_name).requires_grad_(False)
    loader=DataLoader(ds,batch_size=a.batch_size,num_workers=a.workers,shuffle=False)
    from tqdm import tqdm
    with torch.no_grad():
        for x,idx in tqdm(loader,desc='cache'):
            with amp_context(a): c,p=features(backbone,x.to(a.device))
            for j,i in enumerate(idx.tolist()):
                save_atomic({'cls':c[j].cpu().to(torch.float16 if a.cache_dtype=='fp16' else torch.float32),'patches':p[j].cpu().to(torch.float16 if a.cache_dtype=='fp16' else torch.float32)},a.out/f'{i:08d}.pt')
    save_atomic({**cache_identity(a),'count':len(ds),'storage':a.cache_dtype},a.out/'meta.pt')


def run(a):
    validate(a)
    if a.batch_size < 2 or a.accum < 1 or a.epochs < 1 or a.hidden < 1 or min(a.tau_pool,a.tau_con)<=0 or min(a.lambda_gld,a.lambda_lld,a.lambda_ggd)<0 or a.affinity_sample<0:
        raise ValueError('Invalid training hyperparameters')
    random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark=False
    adapter_on, blocks, lld, ggd=ARMS[a.arm]
    if blocks: blocks=a.last_blocks
    if a.cache and blocks: raise ValueError('Offline cache is only valid for frozen backbone')
    if a.control != 'none' and a.arm not in ('01','02'): raise ValueError('Controls restricted to adapter arms 01/02')
    if a.arm=='00' and a.control!='none': raise ValueError('Baseline has no distillation control')
    mapping=load_map(a); identity=spec(a)
    teacher=None if a.cache or a.arm=='00' else load_backbone(a.device,a.hub_repo,a.model_name)
    student=make_student(teacher,blocks) if teacher is not None else None
    adapter=Adapter(mapping.weight.shape[0],a.hidden,adapter_on).to(a.device)
    train_map=mapping
    if a.control=='random':
        import copy
        train_map=copy.deepcopy(mapping)
        g=torch.Generator().manual_seed(a.seed+101)
        w=torch.randn(mapping.weight.shape,generator=g)
        u,_,v=torch.linalg.svd(w,full_matrices=False)
        train_map.weight.copy_((u@v).to(a.device))
    # Image-only control: use DINO native cosine space, not CA, during training only.
    def visual(x): return F.normalize(x.float(),dim=-1) if a.control=='visual' else train_map.visual(x)
    a.out.mkdir(parents=True,exist_ok=True)
    output=a.out/'model.pt'
    if output.exists() and not a.resume: raise FileExistsError(output)
    def payload(epoch):
        return {'spec':identity,'arm':a.arm,'control':a.control,'hidden':a.hidden,'adapter_on':adapter_on,
                'last_blocks':blocks,'adapter':adapter.state_dict(),'backbone':trainable_state(student) if student is not None else {},'epoch':epoch}
    if a.arm=='00':
        if a.resume and output.exists():
            old=torch.load(output,map_location='cpu',weights_only=True)
            if old['spec']!=identity: raise ValueError('Baseline mapping mismatch')
            return
        save_atomic(payload(0),output); print('ATAS-00 identity baseline saved'); return
    if a.cache:
        ds=CacheDataset(a.cache,expected={k:v for k,v in cache_identity(a).items() if v is not None})
    else:
        if not a.image_root: raise ValueError('--image-root or --cache required')
        ds=image_dataset(a.image_index,a.image_root,a.image_size,a.limit,a.seed)
    if len(ds)<a.batch_size: raise ValueError('Dataset smaller than one full batch')
    params=list(adapter.parameters()) + ([p for p in student.parameters() if p.requires_grad] if blocks else [])
    groups=[]
    if adapter_on: groups.append({'params':list(adapter.parameters()),'lr':a.lr})
    if blocks: groups.append({'params':[p for p in student.parameters() if p.requires_grad],'lr':a.backbone_lr})
    opt=torch.optim.AdamW(groups,weight_decay=a.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=a.amp=='fp16' and a.device.startswith('cuda'))
    start=0; history=[]
    config={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','out','epochs','workers','device')}
    if a.init_from and not a.resume:
        initial=torch.load(a.init_from,map_location='cpu',weights_only=True)
        if initial['spec']!=identity or initial['hidden']!=a.hidden or not adapter_on or not initial['adapter_on'] or initial['control']!='none' or initial['backbone']:
            raise ValueError('Warm start requires a matching adapter-only checkpoint')
        adapter.load_state_dict(initial['adapter'])
    if a.resume:
        ck=torch.load(output,map_location='cpu',weights_only=True)
        if ck['spec']!=identity or ck['config']!=config: raise ValueError('Resume configuration mismatch')
        adapter.load_state_dict(ck['adapter']);
        if blocks: restore_backbone(student,ck['backbone'])
        opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler']); start=ck['epoch']; history=ck['history']
        if start>=a.epochs: print('Requested epochs already complete'); return
    from tqdm import tqdm
    for epoch in range(start,a.epochs):
        torch.manual_seed(a.seed+epoch)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed+epoch)
        loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,drop_last=True,num_workers=a.workers,
                          generator=torch.Generator().manual_seed(a.seed+epoch),pin_memory=a.device.startswith('cuda'))
        sums={}; steps=0; opt.zero_grad(set_to_none=True)
        for step,batch in enumerate(tqdm(loader,desc=f'ATAS-{a.arm} epoch {epoch+1}')):
            if a.cache: tc,tp=(x.to(a.device) for x in batch)
            else:
                images=batch[0].to(a.device,non_blocking=True)
                with torch.no_grad(),amp_context(a): tc,tp=features(teacher,images)
            if blocks:
                # eval mode disables stochastic depth; gradients remain enabled in last blocks.
                with amp_context(a): sc,sp=features(student,images)
            else: sc,sp=tc,tp
            with torch.no_grad(): z=visual(global_feature(tc,tp,a.pooling))
            if a.control=='shuffle': z=z.roll(1,0)
            with amp_context(a): adapted=adapter(sp)
            q=visual(adapted)
            pooled,w=selective_pool(q,z,a.tau_pool,a.control=='uniform')
            gl=contrastive(pooled,z,a.tau_con)
            ll=affinity_loss(q if lld=='mapped' else sp,tp,a.affinity_sample) if lld!='none' else gl.new_zeros(())
            gg=contrastive(visual(global_feature(sc,sp,a.pooling)),z,a.tau_con) if ggd else gl.new_zeros(())
            loss=a.lambda_gld*gl+a.lambda_lld*ll+a.lambda_ggd*gg
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            group_len=min(a.accum,len(loader)-(step//a.accum)*a.accum)
            loss_grads={}
            if step==0:
                for name,term,weight in [('gld',gl,a.lambda_gld),('lld',ll,a.lambda_lld),('ggd',gg,a.lambda_ggd)]:
                    if term.requires_grad:
                        gs=torch.autograd.grad(term*weight,params,retain_graph=True,allow_unused=True)
                        loss_grads['weighted_'+name+'_grad_norm']=float(torch.stack([g.detach().float().norm().square() for g in gs if g is not None]).sum().sqrt()) if any(g is not None for g in gs) else 0.
            scaler.scale(loss/group_len).backward()
            metrics={'loss':loss.item(),'gld':gl.item(),'lld':ll.item(),'ggd':gg.item(),**pooling_stats(w,q),**loss_grads}
            if (step+1)%a.accum==0 or step+1==len(loader):
                scaler.unscale_(opt)
                norm=torch.nn.utils.clip_grad_norm_(params,a.clip,error_if_nonfinite=not scaler.is_enabled())
                metrics['grad_norm']=float(norm) if torch.isfinite(norm) else None
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            for k,v in metrics.items():
                if v is not None:
                    total,n=sums.get(k,(0.,0)); sums[k]=(total+v,n+1)
            steps+=1
        rec={'epoch':epoch+1,'batches':steps,**{k:v/n for k,(v,n) in sums.items()}}
        history.append(rec); print(json.dumps(rec),flush=True)
        ck=payload(epoch+1); ck.update(config=config,optimizer=opt.state_dict(),scaler=scaler.state_dict(),history=history)
        save_atomic(ck,output)
        (a.out/'history.json').write_text(json.dumps(history,indent=2))
        (a.out/'config.json').write_text(json.dumps({**config,**identity,'epochs':a.epochs},indent=2))


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train'); common(t); data_args(t)
    t.add_argument('--arm',choices=list(ARMS),required=True); t.add_argument('--out',type=Path,required=True)
    t.add_argument('--init-from',type=Path,help='Optional warm start from adapter-only model; use separate output directory'); t.add_argument('--cache',type=Path); t.add_argument('--resume',action='store_true'); t.add_argument('--epochs',type=int,default=5)
    t.add_argument('--last-blocks',type=int,choices=[1,2],default=1); t.add_argument('--hidden',type=int,default=256)
    t.add_argument('--lr',type=float,default=1e-4); t.add_argument('--backbone-lr',type=float,default=1e-5)
    t.add_argument('--weight-decay',type=float,default=0.01); t.add_argument('--clip',type=float,default=1.)
    t.add_argument('--accum',type=int,default=1); t.add_argument('--tau-pool',type=float,default=1.); t.add_argument('--tau-con',type=float,default=1.)
    t.add_argument('--lambda-gld',type=float,default=1.); t.add_argument('--lambda-lld',type=float,default=.01); t.add_argument('--lambda-ggd',type=float,default=1.)
    t.add_argument('--affinity-sample',type=int,default=0); t.add_argument('--control',choices=['none','random','shuffle','uniform','visual'],default='none')
    c=sub.add_parser('cache'); common(c); data_args(c); c.add_argument('--out',type=Path,required=True); c.add_argument('--cache-dtype',choices=['fp16','fp32'],default='fp32')
    a=p.parse_args(); (run if a.action=='train' else cache_main)(a)

if __name__=='__main__': main()
