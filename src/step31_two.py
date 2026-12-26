"""COCO FOSCTTM and Flickr30k R@1. Example commands from the repository root:
  python src/step31_two.py check
  python src/step31_two.py coco --seeds 0 1 2 3 4
  python src/step31_two.py flickr --method e2
  python src/step31_two.py flickr --method ca
  python src/step31_two.py summary --seeds 0 1 2 3 4
Relative data, checkpoint and output arguments resolve from the repository root.
Default --seeds 0. --ca-root points at the parent of seed_00. Use a new
--out if replacing checkpoints, changing weights or evaluating new images.
Global encoders follow dominik-schnaus/unpaired-rosetta modalities/image_captions/encoders.py.
For offline use, set DINO_HUB, IBOT_HUB, FRANCA_HUB to local source dirs
with previously cached weights, QWEN_PATH to a local Qwen3-Embedding-8B.
"""
import gc, hashlib, os
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import torch
from torch.nn.functional import normalize
from consensusalign.core import ConsensusAlign
from consensusalign.data import read_tensor, load_features, read_manifest, seed_at
from consensusalign._wp.randomness import Randomness


F = 'flickr30k'
V = ['dinov2_b','dinov2_g','franca_cls','franca_mean','ibot_swin','ibot_b']
T = ['mpnet','qwen3_embedding']
H = [f'dinov2_b_head{i:02d}' for i in range(12)]
E = ['mpnet','clip_vitl14','distilroberta']

VAL = {'ca': ROOT / 'configs/coco_val.json',
       'e2': ROOT / 'configs/attention_consensus_e2_t3/val/e2_t3.json'}

def repo_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def flickr_index(root,cache):
    rows=[]
    src=root/'dataset_flickr30k.json'
    for item in json.loads(src.read_text(encoding='utf-8-sig'))['images']:
        if item['split']!='test':
            continue
        name=item['filename']
        require(Path(name).name==name, f'Unexpected Flickr filename {name}')
        path=root/'flickr30k-images'/name
        require(path.is_file(),f'Missing {path}')
        caps=[sent['raw'] for sent in item['sentences']]
        require(len(caps)==5 and all(c.strip() for c in caps),f'{name}: expected five captions')
        rows.append({'file_name':name,'image_id':Path(name).stem,'captions':caps})
    require(len(rows)==len({r['file_name'] for r in rows})==1000, 'Need 1000 unique Karpathy test images')
    key=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    cache=cache/key
    save(cache/'index.json',{'images':rows,'sha256':key})
    print('Flickr test: 1000 images / 5000 captions',cache)
    return rows,cache

def hub(group,entry,**kw):
    local=os.environ.get(group+'_HUB')
    refs={'DINO':'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8',
          'IBOT':'NeovisionSAS/ibot:223e3c109d37ff71c5d94a73442e8cfbe96261ca',
          'FRANCA':'valeoai/Franca:52653cdd2f94fc7e4dd12655cf326b181a48091d'}
    if local:
        return torch.hub.load(local,entry,source='local',**kw)
    ref='facebookresearch/dinov2' if entry=='dinov2_vitb14_reg' else refs[group]
    return torch.hub.load(ref,entry,trust_repo=True,skip_validation=True,**kw)

@torch.inference_mode()
def vision_features(names,rows,args):
    from ovss.attention_consensus.extraction.extract_dino_attention import IndexedImages, encode_views, get_last_attention_module
    from torchvision import transforms as tr
    from tqdm import tqdm
    heads=names==H
    name=names[0]
    data=IndexedImages(rows,args.raw/'flickr30k-images',448 if heads else 224)
    if heads:
        net=hub('DINO','dinov2_vitb14_reg',pretrained=True)
        att=get_last_attention_module(net)
    else:
        mean=(0.485,0.456,0.406)
        std=(0.229,0.224,0.225)
        if name.startswith('dinov2'):
            net=hub('DINO','dinov2_vitb14' if name=='dinov2_b' else 'dinov2_vitg14',pretrained=True)
            data.transform=tr.Compose([tr.PILToTensor(),tr.Resize((224,224),antialias=True),
                                       tr.ConvertImageDtype(torch.float32),tr.Normalize(mean,std)])
        else:
            data.transform=tr.Compose([tr.Resize((224,224),interpolation=tr.InterpolationMode.BICUBIC),
                                       tr.ToTensor(),tr.Normalize(mean,std)])
            if name.startswith('ibot'):
                net=hub('IBOT','swint_14' if name=='ibot_swin' else 'vitb_16')
            else:
                net=hub('FRANCA','franca_vitg14',weights='LAION',img_size=224,use_rasa_head=False)
    net=net.eval().to(args.device)
    batches=[]
    for images,_ in tqdm(torch.utils.data.DataLoader(data,batch_size=args.batch,shuffle=False),desc=name):
        if heads:
            z=encode_views(net,att,images,args.device)[:,2:,:]
        elif name.startswith('ibot'):
            z=net(images.to(args.device),return_all_tokens=True).mean(1)[:,None,:]
        else:
            feat=net.forward_features(images.to(args.device))
            cls=feat['x_norm_clstoken'][:,None,:]
            avg=torch.cat([cls,feat['x_norm_regtokens'],feat['x_norm_patchtokens']],1).mean(1,keepdim=True)
            z=torch.cat([cls,avg],1) if name=='franca_cls' else avg
        require(z.ndim==3 and z.shape[1]==len(names),f'Unexpected {name} shape {z.shape}')
        batches.append(z.float().cpu())
    return torch.cat(batches).unbind(1)

@torch.inference_mode()
def text_features(name,rows,args):
    from transformers import AutoTokenizer,AutoModel
    from tqdm import tqdm
    from ovss.attention_consensus.e2_t3.encoders import MODELS,CLIPText
    texts=[cap for row in rows for cap in row['captions']]
    qwen=name=='qwen3_embedding'
    batch=args.qwen_batch if qwen else args.batch*5
    if name=='clip_vitl14':
        clip=CLIPText(args.device)
    else:
        path=os.environ.get('QWEN_PATH','Qwen/Qwen3-Embedding-8B') if qwen else MODELS[name]
        tok=AutoTokenizer.from_pretrained(path)
        dtype=torch.bfloat16 if qwen and args.device.type=='cuda' else torch.float32
        net=AutoModel.from_pretrained(path,torch_dtype=dtype).eval().to(args.device)
        if qwen:
            tok.padding_side='left'
            if tok.pad_token_id is None:
                tok.pad_token=tok.eos_token
    out=[]
    for i in tqdm(range(0,len(texts),batch),desc=name):
        chunk=texts[i:i+batch]
        if name=='clip_vitl14':
            z=clip.encode(chunk)
        else:
            tokens=tok(chunk,padding=True,truncation=True,max_length=8192 if qwen else 128,return_tensors='pt').to(args.device)
            h=net(**tokens,**({'use_cache':False} if qwen else {})).last_hidden_state
            if qwen:
                z=h[:,-1].float()
            else:
                mask=tokens.attention_mask.unsqueeze(-1)
                z=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
        out.append(normalize(z.float(),dim=-1).cpu())
    return torch.cat(out).reshape(len(rows),5,-1)

def prepare(method,rows,cache,args):
    groups=[H] if method=='e2' else [['dinov2_b'],['dinov2_g'],['franca_cls','franca_mean'],['ibot_swin'],['ibot_b']]
    groups+=[[t] for t in (E if method=='e2' else T)]
    for names in groups:
        is_text=names[0] in T+E
        paths=[cache/('text' if is_text else 'vision')/(n+'.pt') for n in names]
        if all(p.is_file() for p in paths):
            print('Reusing',names)
            continue
        print('Extracting',names,flush=True)
        values=[text_features(names[0],rows,args)] if is_text else vision_features(names,rows,args)
        for p,y in zip(paths,values,strict=True):
            dim={'dinov2_g':1536,'franca_cls':1536,'franca_mean':1536,'qwen3_embedding':4096}.get(p.stem,768)
            shape=(1000,5,dim) if is_text else (1000,dim)
            require(tuple(y.shape)==shape and torch.isfinite(y).all() and (y.norm(dim=-1)>0).all(),f'Invalid {p} {y.shape}')
            p.parent.mkdir(exist_ok=True,parents=True)
            temp=p.with_suffix('.tmp')
            torch.save(y.clone().contiguous(),temp)
            temp.replace(p)
        del values
        gc.collect()
        if args.device.type=='cuda':
            torch.cuda.empty_cache()

@torch.inference_mode()
def score(task, model, v, t, x, y, labels, block):
    m=model.interface(v,t)
    m.mean_x,m.mean_y,m.weight=[a.to(x.device) for a in (m.mean_x,m.mean_y,m.weight)]
    n=len(x)
    if task=='coco':
        rng=Randomness(model.state['seed'])
        ix,iy=rng.permutation(n),rng.permutation(n)
        partner=torch.argsort(iy)[ix].to(x.device)
        x,y=x[ix.to(x.device)],y[iy.to(x.device)]
        total=torch.zeros((),device=x.device,dtype=torch.int64)
        for start in range(0,n,block):
            s=m.similarity(x[start:start+block],y)
            true=s.gather(1,partner[start:start+block,None])
            total+=2*(s>true).sum()+(s==true).sum()-len(s)
        return {'foscttm':total.item()/(2*n*(n-1))}
    if task==F:
        # Sort on CPU as in the reference implementation, including exact ties.
        s=torch.cat([m.similarity(z,y).cpu() for z in x.split(block)])
        i=s.argsort(1,descending=True)[:,0]//5
        j=s.T.argsort(1,descending=True)[:,0]
        return {'i2t_R1_pct':100*(i==torch.arange(n)).sum().item()/n,
                't2i_R1_pct':100*(j==torch.arange(n*5)//5).sum().item()/(n*5)}

def grid(ds,method):
    if method=='e2':
        return H,E
    return (V,T) if ds==F else (V+['dinov3_7b'],T+['qwen3_generative'])

def evaluate(ds,method,model,args,cache):
    labels=None
    vs,ts=grid(ds,method)
    if ds=='coco':
        manifest=read_manifest(Path(VAL[method]))
        vision,text=manifest['vision'],manifest['text']
        n=40504
    else:
        vision={v:cache/'vision'/f'{v}.pt' for v in vs}
        text={t:cache/'text'/f'{t}.pt' for t in ts}
        n=1000
    texts={}
    for t in ts:
        if ds=='coco':
            y=load_features(text[t])
            require(len(y)==n,f'{t}: expected {n} COCO caption groups')
        else:
            raw=read_tensor(text[t])
            shape=(1000,5)
            require(raw.ndim==3 and raw.shape[:2]==shape and raw.is_floating_point()
                    and torch.isfinite(raw).all(),f'{text[t]} must be finite {shape} x D')
            y=normalize(raw.float().flatten(0,1),dim=-1)
        texts[t]=y.to(args.device)
    rows=[]
    for v in vs:
        x=load_features(vision[v]).to(args.device)
        require(x.ndim==2 and len(x)==n,f'{v}: expected {n} images')
        for t,y in texts.items():
            metrics=score(ds,model,v,t,x,y,labels,args.block)
            rows.append(dict(vision=v,text=t,**metrics))
        print(ds,method,v,'OK',flush=True)
        del x
    return dict(pairs=rows,mean={k:statistics.mean(r[k] for r in rows) for k in metrics})

def checkpoint(args,method,i):
    if method=='ca':
        return args.ca_root/f'seed_{i:02d}'/'anchors_0000'/'model.pt'
    return args.e2_root/f'seed_{i}'/'model.pt'

def load_checked(path,method,i):
    if not path.is_file():
        raise FileNotFoundError(f'{path}: verify --ca-root / --e2-root and --seeds')
    model=ConsensusAlign.load(path)
    require(int(model.state['seed'])==int(seed_at(i)),f'{path}: wrong seed')
    for modality,names in zip(['vision','text'],grid('coco',method)):
        require(set(names)<=model.state[modality]['factors'].keys(),f'{path}: wrong {modality} encoders')
    return model

def summarize(args,methods,datasets):
    data=[]
    for method in methods:
        line={'method':method,'n_seeds':len(args.seeds)}
        for ds in datasets:
            vals=[]
            for i in args.seeds:
                rec=json.loads((args.out/method/ds/f'seed_{i}.json').read_text())
                require(rec['seed']==int(seed_at(i)) and rec['method']==method and rec['dataset']==ds,'Bad result identity')
                require(rec['model']==str(checkpoint(args,method,i).resolve()),'Checkpoint path changed')
                vs,ts=grid(ds,method)
                require(len(rec['pairs'])==len(vs)*len(ts),'Incomplete grid')
                if ds==F:
                    require(rec['index']==args.index,'Different Flickr index')
                vals.append(rec['mean'])
            for key in vals[0]:
                a=[r[key] for r in vals]
                line[key]=statistics.mean(a)
                line[key+'_sd']=statistics.stdev(a) if len(a)>1 else None
        data.append(line)
        print(line)
    name='_'.join(datasets+methods+['seeds']+list(map(str,args.seeds)))+'.csv'
    with (args.out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(args.out/name)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task',choices=['check','coco','prepare','flickr','summary'])
    p.add_argument('--method',choices=['ca','e2','both'],default='both')
    p.add_argument('--seeds',nargs='+',type=int,choices=range(5),default=[0])
    p.add_argument('--raw', type=repo_path, default='data/flickr30k')
    p.add_argument('--ca-root', type=repo_path, default='outputs/coco')
    p.add_argument('--e2-root', type=repo_path, default='outputs/ah_consensusalign_multiview/e2_t3')
    p.add_argument('--out', type=repo_path, default='outputs/step31_two')
    p.add_argument('--device',type=torch.device,default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--block',type=int,default=512)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--qwen-batch',type=int,default=8)
    args=p.parse_args()
    require(min(args.block,args.batch,args.qwen_batch)>0 and len(set(args.seeds))==len(args.seeds),'Check batch sizes and seeds')
    torch.backends.cuda.matmul.allow_tf32=False
    methods=['e2','ca'] if args.method=='both' else [args.method]
    cache=None
    args.index=None
    if args.task!='coco':
        rows,cache=flickr_index(args.raw,args.out/'cache'/F)
        args.index=cache.name
    if args.task=='summary':
        return summarize(args,methods,['coco',F])
    ds='coco' if args.task=='coco' else F
    for method in methods:
        if args.task=='check':
            m=read_manifest(Path(VAL[method]))
            for mod,names in zip(['vision','text'],grid('coco',method)):
                for name in names:
                    f=m[mod][name]['path']
                    require(Path(f).is_file(),f'Missing {f}')
            for i in args.seeds:
                path=checkpoint(args,method,i)
                model=load_checked(path,method,i)
                del model
                print('OK',path)
            print('COCO manifest and feature paths OK',VAL[method])
            continue
        if args.task in ('prepare','flickr'):
            if args.task=='flickr':
                for i in args.seeds:
                    path=checkpoint(args,method,i)
                    require(path.is_file(),f'Missing {path}, check roots and seeds')
            prepare(method,rows,cache,args)
            if args.task=='prepare':
                continue
        for i in args.seeds:
            path=checkpoint(args,method,i)
            model=load_checked(path,method,i)
            rec=evaluate(ds,method,model,args,cache)
            del model
            rec.update(method=method,dataset=ds,index=args.index,seed_index=i,seed=int(seed_at(i)),model=str(path.resolve()))
            save(args.out/method/ds/f'seed_{i}.json',rec)
            print(method,ds,i,rec['mean'],flush=True)
    if args.task in ('coco','flickr'):
        summarize(args,methods,[ds])

if __name__=='__main__':
    main()

