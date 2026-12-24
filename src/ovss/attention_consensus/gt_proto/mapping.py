"""Small-set alignment and low-rank native cosine fusion."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from consensusalign.core import ConsensusAlign
from consensusalign.data import seed_at
from consensusalign._wp.linalg import center_and_normalize as center
from ..common import atomic_torch_save, read_json, write_json
from ..e2_t3.encoders import MODELS
from .prepare import SOURCE, TEMPLATES, names


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def texts(a,ds):
    classes = names(ds)
    out = {}
    for name in a.encoders:
        p = a.root/"text"/ds/(name+".pt")
        if read_json(p.with_suffix(".json")) != dict(classes=classes,model_name=MODELS[name],
                                                      prompt_templates=TEMPLATES):
            raise ValueError(f"Wrong text bank {p}")
        out[name] = load(p)
        if out[name].shape != (len(classes),768):
            raise ValueError(f"Invalid shape {p}")
    return out


def sample_views(pool,count,views,size,seed):
    g = torch.Generator().manual_seed(seed+301)
    rows = []
    for bank,n in zip(pool,count.tolist()):
        n = min(n,len(bank))
        if n < 1:
            raise ValueError("Cannot sample empty class")
        if n >= size:
            ids = torch.stack([torch.randperm(n,generator=g)[:size] for _ in range(views)])
        else:
            ids = torch.randint(n,(views,size),generator=g)
        rows.append(F.normalize(bank[ids].float().mean(1),dim=-1))
    return {f"proto{i:02d}":v.contiguous() for i,v in enumerate(torch.stack(rows,dim=1))}


def shuffle(vision,text,seed):
    # Independent orders. Only intra-modality row identities survive this boundary.
    n = len(next(iter(vision.values())))
    def permute(bank,s):
        order = torch.randperm(n,generator=torch.Generator().manual_seed(s))
        if any(len(x)!=n for x in bank.values()):
            raise ValueError("Mismatched prototype counts")
        return {name:x[order].contiguous() for name,x in bank.items()}
    return permute(vision,seed+101),permute(text,seed+202)


def ridge(v,t,lam=.01):
    # Paired T -> V. Solve the smaller dual linear system.
    x,y = t.double(),v.double()
    mx,my = x.mean(0,keepdim=True),y.mean(0,keepdim=True)
    x,y = x-mx,y-my
    w = x.T @ torch.linalg.solve(x@x.T + lam*torch.eye(len(x),dtype=x.dtype),y)
    return dict(ridge=w.float(),mt=mx.float(),mv=my.float(),penalty=lam)


def fit_unpaired(x,y,seed,dim,wp):
    if not 0 < dim < len(next(iter(x.values()))):
        raise ValueError("latent dim must be below number of classes")
    return ConsensusAlign.fit(x,y,seed=seed,latent_dim=dim,weighted=False,anchors=None,wp=wp).state


def train(a,runs):
    visual = load(a.root/"visual.pt")
    pool = None
    t = texts(a,SOURCE)
    for (group,k),out in runs.items():
        seed = seed_at(k)
        if (out/"model.pt").exists():
            print("Reusing",out)
            continue
        v = {"proto00":visual["mean"]}
        y = {"mpnet":t["mpnet"]} if group in ("B1","P1") else t
        if group=="P3":
            if pool is None:
                pool = load(a.root/"pool.pt")
            v = sample_views(pool,visual["count"],a.views,a.draw,seed)
        if group=="B1":
            state = ridge(v["proto00"],y["mpnet"])
        else:
            x,z = shuffle(v,y,seed)
            state = fit_unpaired(x,z,seed,a.dim,a.wp)
        write_json(out/"run.json",dict(group=group,seed_index=k,seed=seed,
                   visual_views=len(v),text_encoders=list(y),paired=group=="B1",
                   fit_classes=len(visual["mean"]),anchors=0,source=SOURCE,
                   latent_dim=None if group=="B1" else a.dim,
                   wp=None if group=="B1" else vars(a.wp)))
        atomic_torch_save(state,out/"model.pt")
        print("Saved",out)


class Scorer:
    """Exact factorization of mean native scores. Inputs are unit patch features."""
    def __init__(self,state,text,device):
        self.error = None
        self.model = None
        if "ridge" in state:
            self.bank = F.normalize((text["mpnet"]-state["mt"]) @ state["ridge"]+state["mv"],
                                    dim=1).to(device)
            self.maps = 1
            self.nt = ["mpnet"]
            return
        self.model = ConsensusAlign(state)
        v,t = state["vision"],state["text"]
        self.nv,self.nt = v["order"],t["order"]
        self.maps = len(self.nv)*len(self.nt)
        self.mv = torch.stack([v["means"][h] for h in self.nv]).to(device)
        self.left = torch.stack([v["factors"][h] @ state["bridge"] for h in self.nv]).to(device)
        self.q = {m:center(text[m],t["means"][m]) for m in self.nt}
        # Each text factor has orthonormal columns, even for 64-D latent maps.
        parts = []
        for m in self.nt:
            b = t["factors"][m]
            if (b.T@b-torch.eye(b.shape[1])).abs().max() > 1e-4:
                raise ValueError("Unexpected non-isometric text factor")
            parts.append(self.q[m]@b)
        self.bank = torch.stack(parts).mean(0).to(device)

    def reference(self,x):
        if self.model is None:
            return x @ self.bank.T
        total = 0.
        for h in self.nv:
            for m in self.nt:
                native = self.model.interface(h,m)
                z = center(x,native.mean_x.to(x.device)) @ native.weight.to(x.device)
                total = total + F.normalize(z,dim=-1) @ self.q[m].to(x.device).T
        return total/self.maps

    def score(self,x,verify=False):
        if self.model is None:
            return x @ self.bank.T
        shape = x.shape
        x = x.reshape(-1,shape[-1])
        z = center(x.unsqueeze(0),self.mv)
        scores = F.normalize(torch.bmm(z,self.left),dim=-1).mean(0) @ self.bank.T
        if self.error is None or verify:
            n = len(x) if verify else min(len(x),64)
            err = float((self.reference(x[:n])-scores[:n]).abs().max())
            if not err <= 1e-4:
                raise RuntimeError(f"Fast/native mismatch: {err}")
            self.error = max(self.error or 0.,err)
        return scores.reshape(*shape[:-1],-1)
