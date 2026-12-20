"""Select visual views only after the upstream split. Head numbers are zero-based."""
import csv
import itertools
import sys
from pathlib import Path
from consensusalign.data import read_manifest, read_tensor, seed_at
from ..common import (make_unpaired_split, validate_manifest_identity, resolve_index_path,
                      write_json, atomic_torch_save)
import numpy as np
import torch

NAMES = [f'dinov2_b_head{i:02d}' for i in range(12)]


def candidates(k):
    if not 2 <= k <= 12:
        raise ValueError('K must be 2..12')
    groups = np.array(list(itertools.combinations(range(12), k)))
    a,b = np.triu_indices(k,1)
    return groups, groups[:,a], groups[:,b]


def similarities(features, rows):
    blocks = []
    for ids in rows.split(256):
        x = torch.stack([t.index_select(0,ids) for t in features],1).float()
        norm = x.norm(dim=-1,keepdim=True)
        if not torch.isfinite(norm).all() or (norm < 1e-10).any():
            raise ValueError('Invalid or zero head feature')
        z = x/norm
        blocks.append(torch.bmm(z,z.transpose(1,2)).numpy())
    return np.concatenate(blocks)


def choose(s, cand, mode, rng):
    groups,a,b = cand
    out = []
    for start in range(0,len(s),256):
        block = s[start:start+256]
        if mode.startswith('random'):
            idx = rng.integers(len(groups),size=len(block))
        else:
            d = 1-block[:,a,b].mean(-1,dtype=np.float64)
            idx = d.argmin(1) if mode=='min' else d.argmax(1)
        g = groups[idx]
        sub = block[np.arange(len(g))[:,None,None],g[:,:,None],g[:,None,:]]
        central = sub.sum(2)-sub.diagonal(axis1=1,axis2=2)
        out.append(np.take_along_axis(g,np.argsort(-central,axis=1,kind='stable'),1))
    return np.concatenate(out)


def main(root, dest, seed_idx, k, scope, modes):
    torch.set_num_threads(4)
    seed = int(seed_at(seed_idx))
    cand = candidates(k)
    groups,a,b = cand
    for split in ('train','val'):
        path = root/split/'e2_t3.json'
        m = read_manifest(path)
        rows,sha = validate_manifest_identity(path,m)
        m['row_index'] = str(resolve_index_path(path,m))
        if set(m['vision'])!=set(NAMES) or set(m['text'])!={'mpnet','clip_vitl14','distilroberta'} or m['layout']!='paired-corpus':
            raise ValueError('Expected original E2-T3 manifest')
        ids = [str(r['image_id']) for r in rows]
        feats = [read_tensor(m['vision'][name]['path']) for name in NAMES]
        if any(t.shape!=(len(ids),768) or t.dtype!=feats[0].dtype for t in feats):
            raise ValueError('Expected 12 matching [N,768] features')
        if split=='train':
            use,_,report = make_unpaired_split(ids,seed)
            s = similarities(feats,use)
            avg = s.mean(0,dtype=np.float64)
            scores = 1-avg[a,b].mean(1)
            dest.mkdir(parents=True,exist_ok=True)
            np.save(dest/'head_similarity.npy',avg)
            with (dest/'subsets.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['heads','global_hisd'])
                for i in scores.argsort(kind='stable'):
                    w.writerow([' '.join(map(str,groups[i])),scores[i]])
        elif scope=='instance':
            use = torch.arange(len(ids))
            s = similarities(feats,use)
        for mode in modes:
            if mode not in ('min','max','all','random') and not (mode.startswith('random') and mode[6:].isdigit()):
                raise ValueError(mode)
            folder = dest/mode
            target = folder/split/'e2_t3.json'
            if (folder/f'seed_{seed_idx}'/'model.pt').exists():
                raise FileExistsError('Trained run exists. Use train/alignment/ovss or a fresh OUT_ROOT.')
            target.parent.mkdir(parents=True,exist_ok=True)
            rng = np.random.default_rng([seed%2**32,int(mode[6:] or 0),int(scope=='instance' and split=='val')])
            if scope=='global' or mode=='all':
                if mode=='all':
                    g=np.arange(12)
                else:
                    i={'min':scores.argmin(),'max':scores.argmax()}.get(mode,rng.integers(len(groups)))
                    g=groups[i]
                vision={NAMES[j]:m['vision'][NAMES[j]] for j in g}
                chosen=np.broadcast_to(g,(len(use),len(g)))
            else:
                chosen=choose(s,cand,mode,rng)
                vision={}
                np.savez(target.parent/'choices.npz',rows=use.numpy(),heads=chosen)
                for j in range(k):
                    name=f'rank{j:02d}'
                    file=target.parent/(name+'.pt')
                    buf=torch.zeros_like(feats[0])
                    for h,t in enumerate(feats):
                        ix=use[torch.from_numpy(chosen[:,j]==h)]
                        buf[ix]=t[ix]
                    atomic_torch_save(buf,file)
                    write_json(str(file)+'.meta.json',dict(image_ids=ids,image_index_sha256=sha,
                               feature_shape=list(buf.shape),seed=seed,unused_rows_zero=(split=='train')))
                    vision[name]={'path':str(file.resolve())}
            write_json(target,dict(m,vision=vision,experiment='e2_t3_hisd',seed_index=seed_idx))
            if split=='train':
                u,v=np.triu_indices(chosen.shape[1],1)
                d=1-s[np.arange(len(s))[:,None],chosen[:,u],chosen[:,v]].mean(1,dtype=np.float64)
                meta=dict(scope=scope,mode=mode,seed_index=seed_idx,split=report,views=list(vision),
                          mean=float(d.mean()),std=float(d.std()),frequency=(np.bincount(chosen.ravel(),minlength=12)/len(s)).tolist())
                write_json(folder/'selection.json',meta)
                print(mode,meta['mean'],list(vision),flush=True)


if __name__=='__main__':
    _,root,dest,i,k,scope,*modes=sys.argv
    main(Path(root),Path(dest),int(i),int(k),scope,modes)
