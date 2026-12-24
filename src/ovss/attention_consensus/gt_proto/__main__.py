"""Run from the MultiViewSeg repository root."""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
import torch

from consensusalign.core import WPConfig
from ..common import read_json, write_json
from ..e2_t3_fast.__main__ import DATASETS, config, flag
from ..e2_t3_fast.ovss import files, samples
from . import prepare as prep
from .mapping import train
from .evaluate import alignment, ovss, summary


def number(key,default):
    v = int(os.getenv(key,str(default)))
    if v<1:
        raise ValueError(f"{key} must be positive")
    return v


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices="check selftest probe visual classes prepare train alignment ovss summary all".split())
    a = p.parse_args()
    env = os.getenv
    run = env("RUN","coco171")
    if not re.fullmatch("[A-Za-z0-9_-]+",run):
        p.error("RUN must be a simple name")
    a.root = Path("outputs/ah_consensusalign_multiview/gt_proto")/run
    if Path("outputs").resolve() not in a.root.resolve().parents:
        p.error("Output directory escaped outputs")
    a.data = Path(env("DATA_ROOT","data")).expanduser()
    a.device = torch.device(env("DEVICE","cuda:0"))
    a.datasets = env("BENCHMARKS",DATASETS).split()
    a.groups = env("METHODS","B1 P1 P2 P3").split()
    a.seeds = list(map(int,env("SEED_INDICES","0").split()))
    for values,choices in [(a.datasets,DATASETS.split()),(a.groups,["B1","P1","P2","P3"]),
                            (a.seeds,range(5))]:
        if not values or len(set(values))!=len(values) or not set(values)<=set(choices):
            p.error(f"Invalid or repeated selection {values}")
    a.encoders = list(prep.MODELS) if set(a.groups)&{"P2","P3"} else ["mpnet"]
    a.fmt = env("MASK_FORMAT","train171")
    a.tau = float(env("TAU",".9"))
    a.cap = number("POOL_CAP",4096)
    a.views = number("VIEWS",12)
    a.draw = number("DRAW",256)
    a.dim = number("LATENT_DIM",64)
    a.wp = WPConfig(num_clusters=number("CLUSTERS",10),num_restarts=number("RESTARTS",100),
                    batch_size=171,num_iterations=number("ITERATIONS",100),
                    num_workers=number("WP_WORKERS",4),num_threads=number("WP_THREADS",4))
    a.limit = int(env("MAX_IMAGES","0"))
    a.batch = number("CROP_BATCH_SIZE",4)
    a.chunk = number("CLASS_CHUNK",30)
    a.bg = float(env("BG_THRESHOLD")) if env("BG_THRESHOLD") else None
    a.pamr,a.skip = flag("PAMR"),flag("SKIP_EXISTING","1")
    if not .5<=a.tau<=1 or a.dim>=171 or a.wp.num_clusters>171 or a.draw>a.cap:
        p.error("Require .5<=TAU<=1, LATENT_DIM<171, CLUSTERS<=171, DRAW<=POOL_CAP")
    if a.limit<0 or (a.pamr and a.chunk%30):
        p.error("MAX_IMAGES must be nonnegative, PAMR needs CLASS_CHUNK divisible by 30")
    if a.fmt not in ("train171","raw182") or (a.fmt=="raw182" and env("MASK_SUFFIX")!=".png"):
        p.error("Use train171 or set MASK_FORMAT=raw182 MASK_SUFFIX=.png explicitly")
    return a


def guard(a,create):
    path = a.root/"experiment.json"
    spec = dict(version=1,classes=prep.names(prep.SOURCE),data=str(a.data.resolve()),
                train_images=os.getenv("TRAIN_IMAGES"),train_masks=os.getenv("TRAIN_MASKS"),
                suffix=os.getenv("MASK_SUFFIX","_labelTrainIds.png"),mask_format=a.fmt,
                tau=a.tau,pool_cap=a.cap,draw=a.draw,views=a.views,dim=a.dim,
                wp=vars(a.wp),bg=a.bg,templates=prep.TEMPLATES,models=prep.MODELS)
    if len(spec["classes"])!=171:
        raise ValueError("COCO-Stuff config must use contiguous 171-class order")
    if path.exists():
        old = read_json(path)
        if old!=spec:
            raise ValueError(f"Changed {[k for k in spec if old.get(k)!=spec[k]]}. Choose a fresh RUN.")
    elif create:
        write_json(path,spec)
    else:
        raise FileNotFoundError(f"Run prepare before {a.stage}: {path}")


def probe(a,items,encode):
    ds = prep.TrainSet(items[:8],a.tau,a.fmt)
    x,y = next(iter(torch.utils.data.DataLoader(ds,batch_size=len(ds))))
    print("COCO training pairs",len(items),items[0],"valid patches in first batch",int((y>=0).sum()))
    if encode:
        with torch.inference_mode():
            z,_ = prep.DINOv2Reg(a.device).encode(x,need_attention=False)
            assert tuple(z.shape)==(len(ds),1024,768)
            print("DINO",z.shape)
            for name in a.encoders:
                f = prep.encode_model(name,a.device)
                v = f(["a photo of a dog","tree"])
                assert v.shape==(2,768) and torch.isfinite(v).all()
                print(name,v.shape)
                del f


def main():
    a = options()
    stage = a.stage
    if stage not in ("summary","train") and a.device.type=="cuda":
        torch.cuda.set_device(a.device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print(torch.cuda.get_device_name(),torch.__version__)
    if stage=="selftest":
        from .selftest import test
        test(a.device)
        return
    runs = {(g,k):a.root/g/f"seed_{k}" for g in a.groups for k in ([0] if g=="B1" else a.seeds)}
    print("Output",a.root,"models",list(runs),"datasets",a.datasets)
    if stage in ("check","probe"):
        import pylibmgm
        probe(a,prep.pairs(a.data),stage=="probe")
        a.limit = 1
        for ds in a.datasets:
            cfg = read_json(config(ds))
            n = len(prep.names(ds))
            next(samples(files(a,cfg),cfg,n,False))
            print(ds,n,"first evaluation sample OK")
        print(stage,"OK")
        return
    guard(a,stage in ("prepare","classes","visual","all"))
    if stage in ("prepare","classes","all"):
        prep.text_banks(a)
    if stage in ("visual","prepare","all"):
        if not (a.root/"visual.pt").is_file():
            prep.extract(a,prep.pairs(a.data))
        else:
            print("Reusing",a.root/"visual.pt")
    if stage in ("train","all"):
        train(a,runs)
    if stage in ("alignment","all"):
        alignment(a,runs)
    if stage in ("ovss","all"):
        ovss(a,runs)
    if stage=="summary" or (stage=="all" and not a.limit):
        summary(a,runs)


if __name__=="__main__":
    main()
