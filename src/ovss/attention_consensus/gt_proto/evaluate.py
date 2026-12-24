"""Use the repository's fast retrieval, sliding windows and streamed class argmax."""
from __future__ import annotations

import csv
from collections import defaultdict
from statistics import mean, pstdev
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from consensusalign._wp.assignment import hungarian_matching
from consensusalign.core import linear_cka
from ovss.dino_backend import DINOv2Reg
from ovss.evaluate import update_confusion
from ..common import read_json, write_json
from ..e2_t3_fast import ovss as fast
from ..e2_t3_fast.__main__ import config
from ..e2_t3_fast.alignment import ranks, retrieve
from .prepare import SOURCE, names
from .mapping import Scorer, load, texts


def geometry(x,y,k=10):
    """True row identity is used for evaluation only. Global to Dense, App. A.1."""
    def neighbors(z):
        gram = z @ z.T
        centered = gram-gram.mean(0)-gram.mean(1,keepdim=True)+gram.mean()
        ids = gram.fill_diagonal_(-torch.inf).topk(k,dim=1).indices
        mask = torch.zeros_like(gram).scatter_(1,ids,1.)
        return mask, (mask*centered).flatten()
    a,u = neighbors(x)
    b,v = neighbors(y)
    return dict(linear_cka=linear_cka(x,y),knn_overlap=float((a*b).sum()/(len(x)*k)),
                cknna=float(F.cosine_similarity(u,v,dim=0)),k=k)


def alignment_metrics(s):
    # Represent the small fused score matrix as S @ I.T for fast retrieval.
    n = len(s)
    eye = torch.eye(n,device=s.device)
    owners = torch.arange(n,device=s.device)
    recall,_ = retrieve(s,eye,owners,n,n)
    result = {}
    for src,key,m in [("i2t","v2t",s),("t2i","t2v",s.T.contiguous())]:
        d = ranks(m,eye,42,n)
        gt = m.diagonal()[:,None]
        rank = 1+(m>gt).sum(1)+.5*((m==gt).sum(1)-1)
        d["MRR"] = float((1/rank).mean())
        d.update({f"R@{k}":recall[f"{src}_R@{k}"] for k in (1,5,10)})
        result[key] = d
    i,j = hungarian_matching(s)
    result["hungarian_accuracy"] = float((i==j).float().mean())
    return result


@torch.inference_mode()
def alignment(a,runs):
    # The ordered source banks are re-opened only after fitting. Compare the
    # same all-patch means, including for the fitted stochastic P3 models.
    x = load(a.root/"visual.pt")["mean"].to(a.device)
    t = texts(a,SOURCE)
    diagnostics = {name:geometry(x,y.to(a.device)) for name,y in t.items()}
    for key,out in runs.items():
        sc = Scorer(load(out/"model.pt"),t,a.device)
        s = sc.score(x,verify=True)
        report = alignment_metrics(s)
        report.update(protocol="in_sample_category_recovery_all_patch_mean",n=len(x),
                      native_maps=sc.maps,fast_max_error=sc.error,
                      raw_geometry={m:diagnostics[m] for m in sc.nt})
        write_json(out/"alignment.json",report)
        print(key,"V2T",report["v2t"],"T2V",report["t2v"])


@torch.inference_mode()
def ovss(a,runs):
    model = None
    refiner = None
    if a.pamr:
        from ..e2_t3.refine import CropPAMR
        refiner = CropPAMR(a.device)
    suffix = ("_pamr" if a.pamr else "")+(f"_smoke{a.limit}" if a.limit else "")
    for ds in a.datasets:
        filename = ds+"_dense"+suffix+".json"
        targets = {k:p/filename for k,p in runs.items() if not (a.skip and (p/filename).exists())}
        if not targets:
            continue
        cfg = read_json(config(ds))
        classes = names(ds)
        n = len(classes)
        threshold = a.bg if ds in ("voc21","context60") else None
        if threshold is not None and (classes[0]!="background" or not -1<=threshold<=1):
            raise ValueError("Invalid background threshold")
        items = fast.files(a,cfg)
        text = texts(a,ds)
        scorers = {k:Scorer(load(runs[k]/"model.pt"),text,a.device) for k in targets}
        conf = {k:np.zeros((n,n+1),dtype=np.int64) for k in targets}
        if model is None:
            model = DINOv2Reg(a.device)
        for image,gt in tqdm(fast.samples(items,cfg,n,True),total=len(items),desc=ds):
            crops,starts,hw = fast.windows(image)
            crops = crops.to(a.device)
            # Native inputs were L2-normalized before prototype construction.
            batches = [F.normalize(model.encode(c,need_attention=False)[0].float(),dim=-1)
                       for c in crops.split(a.batch)]
            for key,sc in scorers.items():
                z = torch.cat([sc.score(p) for p in batches])
                z = z.transpose(1,2).reshape(-1,n,32,32)
                pred = fast.merge_logits(z,crops,starts,hw,gt.shape,a.chunk,refiner,threshold)
                update_confusion(conf[key],gt,pred,int(cfg.get("ignore_index",255)))
        for key,path in targets.items():
            sc = scorers[key]
            report = dict(dataset=ds,num_images=len(items),num_classes=n,group=key[0],
                          seed_index=key[1],PAMR=a.pamr,background_threshold=threshold,
                          native_maps=sc.maps,fast_max_error=sc.error,readout="fast_gt_proto",
                          model=str(runs[key]/"model.pt"),**fast.metrics(conf[key],classes))
            write_json(path,report)
            print(key,ds,"mIoU",report["mIoU"],path)


def summary(a,runs):
    raw,groups = [],defaultdict(list)
    missing = []
    for (group,k),out in runs.items():
        row = dict(group=group,seed=k)
        p = out/"alignment.json"
        if p.exists():
            r = read_json(p)
            for direction in ("v2t","t2v"):
                row.update({direction+"_"+m:v for m,v in r[direction].items()})
            row["hungarian_accuracy"] = r["hungarian_accuracy"]
        else:
            missing.append(str(p))
        for ds in a.datasets:
            p = out/(ds+"_dense"+("_pamr" if a.pamr else "")+".json")
            if p.exists():
                row[ds] = read_json(p)["mIoU"]
            else:
                missing.append(str(p))
        if all(ds in row for ds in a.datasets):
            row["avg_mIoU"] = mean(row[d] for d in a.datasets)
        raw.append(row)
        groups[group].append(row)
    fields = list(dict.fromkeys(k for row in raw for k in row))
    stats = {}
    for group,rows in groups.items():
        stats[group] = {}
        for field in fields[2:]:
            vals = [r[field] for r in rows if field in r]
            if vals:
                stats[group][field] = dict(n=len(vals),mean=mean(vals),std=pstdev(vals))
    prefix = "summary_pamr" if a.pamr else "summary"
    with (a.root/(prefix+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(raw)
    write_json(a.root/(prefix+".json"),dict(benchmarks=a.datasets,metrics=stats,missing=missing))
    print(a.root/prefix,"missing",len(missing),"smoke results excluded")
    for g,r in stats.items():
        print(g,r.get("avg_mIoU","incomplete"))
