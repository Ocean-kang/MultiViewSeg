"""Frozen COCO 7x3 ConsensusAlign -> patch rankings and OVSS in one pass."""
import argparse
import ast
import csv
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from consensusalign.core import ConsensusAlign
from consensusalign.data import seed_at
from consensusalign._wp.randomness import Randomness
from ovss.common import read_json, resolve_classes, sha256_file
from ovss.dino_backend import DINOv2Reg, DenseConsensusScorer
from ovss.evaluate import update_confusion
from ovss.attention_consensus.common import write_json
from ovss.attention_consensus.e2_t3_fast.ovss import (
    files, samples, windows, merge_logits, metrics)
from .metrics import patch_targets, Dense

DATASETS = "voc20 context59 coco_stuff171 ade150 cityscapes voc21 context60".split()
METRICS = ["p2t_foscttm", "t2p_ranking_error", "within_image_p2t_foscttm", "mIoU"]


def load_model(path, k, vision):
    print("Checking", path, flush=True)
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Use --root for the original COCO run.")
    m = ConsensusAlign.load(path)
    s = m.state
    spec = read_json("configs/coco_train.json")
    plan = read_json("configs/reproduce_coco.json")
    if any(set(s[key]["order"]) != set(spec[key]) for key in ("vision", "text")) or (
            len(s["vision"]["order"]), len(s["text"]["order"])) != (7,3):
        raise ValueError("Expected the original seven COCO visual configurations and three text encoders")
    if (s["seed"] != seed_at(k) or s["weighted"] or s["wp"] != plan["wp"]
            or tuple(s["bridge"].shape) != (768,768)):
        raise ValueError("Seed, weighting, WP or latent dimension differs from the COCO plan")
    perm = Randomness(s["seed"]).permutation(82783)
    for key, expected in zip(("vision","text"), (perm[:41391], perm[41391:])):
        if not torch.equal(torch.as_tensor(s["rows"][key]), expected):
            raise ValueError(f"Unexpected disjoint COCO split for {key}")
    if vision not in s["vision"]["factors"]:
        raise ValueError(f"Missing {vision}. Use the matching model type.")
    digest = sha256_file(path)
    if vision == "dinov2_b":
        record = read_json(path.with_name("run.json"))
        if (record["anchors"] != 0 or record["seed_index"] != k or
                record["checkpoint_sha256"] != digest or record["identity"] != s["run_identity"]):
            raise ValueError(f"Expected original zero-anchor run matching {path}")
    # The scorer only needs one native interface. Release the large PCA tensors.
    native = m.interface(vision, "mpnet")
    info = dict(model=str(path.resolve()), checkpoint_sha256=digest, seed_index=k,
                seed=int(s["seed"]), vision=vision, text="mpnet", training_views=[7,3],
                split=[41391,41392], anchor_verification="run.json" if vision=="dinov2_b" else "not reverified")
    print("OK", info, flush=True)
    return native, info


class Interface:
    def __init__(self, mapping):
        self.mapping = mapping

    def interface(self, vision, text):
        return self.mapping


def get_text(a, ds, config, names):
    cached = Path("outputs/ah_consensusalign_multiview/e2_t3/text") / ds / "mpnet.pt"
    p = (a.text or Path("outputs/global_dense/text")) / ds / "mpnet.pt"
    if not a.text and not p.exists() and cached.is_file() and Path(str(cached)+".meta.json").is_file():
        p = cached
    if not p.exists():
        if Path(str(p)+".meta.json").exists():
            raise ValueError(f"Orphan metadata at {p}. Choose another --text.")
        from ovss.encode_text import main as encode
        encode(["--dataset-config",str(config),"--device",str(a.device),
                "--out",str(p),"--max-length","128"])
    print("MPNet class cache", p)
    meta = read_json(str(p)+".meta.json")
    # Check the exact repository prompts without importing transformers for cached runs.
    tree = ast.parse(Path("src/ovss/encode_text.py").read_text(encoding="utf-8"))
    prompts = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
                   and getattr(node.targets[0],"id",None)=="PROMPT_TEMPLATES")
    t = torch.load(p, map_location="cpu", weights_only=True)
    if (meta["classes"] != names or meta["model_name"] != "sentence-transformers/all-mpnet-base-v2"
            or meta["prompt_templates"] != prompts or t.shape != (len(names),768)
            or not torch.isfinite(t).all()):
        raise ValueError(f"Incompatible class prototypes: {p}")
    return t, sha256_file(p)


@torch.inference_mode()
def evaluate(a, ds, models, encoder):
    cfg_path = Path("src/ovss/configs")/(ds+(".json" if ds in ("voc20","voc21") else ".local.json"))
    cfg = read_json(cfg_path)
    names = resolve_classes(cfg, cfg_path)
    n = len(names)
    pairs = files(a, cfg)
    ignore = int(cfg.get("ignore_index",255))
    t, text_sha = get_text(a,ds,cfg_path,names)
    scorers = {k:DenseConsensusScorer(Interface(native), a.vision, "mpnet", t, a.device)
               for k,(native,info) in models.items()}
    conf = {k:np.zeros((n,n+1),dtype=np.int64) for k in models}
    dense = {k:Dense() for k in models}
    errors = {}
    for im, gt in tqdm(samples(pairs,cfg,n,True), total=len(pairs), desc=ds):
        crops, starts, hw = windows(im)
        crops = crops.to(a.device)
        x = torch.cat([encoder.encode(b,need_attention=False)[0] for b in crops.split(a.batch)])
        if x.shape != (len(starts),1024,768):
            raise ValueError(f"Unexpected DINO features {x.shape}")
        if a.norm == "l2":
            x = F.normalize(x.float(),dim=-1)
        idx, y, centers = patch_targets(gt,starts,hw,n,ignore)
        index = torch.as_tensor(idx, device=a.device)
        for k, scorer in scorers.items():
            z = scorer.score(x,None,0.)
            if k not in errors:
                ref = models[k][0].similarity(x[0,:64].cpu(),t)
                errors[k] = float((z[0,:64].cpu()-ref).abs().max())
                if not errors[k] <= 1e-4:
                    raise RuntimeError(f"NativeMap check failed: {errors[k]}")
            if not torch.isfinite(z).all():
                raise ValueError("Non-finite patch scores")
            logits = z.transpose(1,2).reshape(-1,n,32,32)
            pred = merge_logits(logits,crops,starts,hw,gt.shape,a.chunk,None,None)
            update_confusion(conf[k],gt,pred,ignore)
            dense[k].add(z.reshape(-1,n).index_select(0,index).cpu().numpy(),y,centers)
    rows = []
    for k,(_,info) in models.items():
        seg = metrics(conf[k],names)
        row = dict(dataset=ds, seed_index=k, num_images=len(pairs),
                   mIoU=seg["mIoU"], **dense[k].result())
        report = dict(**info, **seg, **dense[k].result(), dataset=ds, num_images=len(pairs),
                      classes=names, text_sha256=text_sha, dataset_config=str(cfg_path),
                      dataset_config_sha256=sha256_file(cfg_path), encoder=a.backbone,
                      input_norm=a.norm, purity=.8, pamr=False, attention_weight=0.,
                      background_threshold=None, native_max_error=errors[k],
                      crop=448, stride=224, max_width=2048, max_images=a.limit)
        write_json(a.out/f"seed_{k}"/f"{ds}.json",report)
        print(row, flush=True)
        rows.append(row)
    return rows


def summarize(a, rows):
    for ds in a.benchmarks:
        group = [r for r in rows if r["dataset"]==ds and isinstance(r["seed_index"],int)]
        if len(group) < 2:
            continue
        for label,fn in [("mean",statistics.mean),("std",statistics.stdev)]:
            agg = dict(dataset=ds,seed_index=label)
            for name in METRICS:
                values = [r[name] for r in group]
                agg[name] = None if None in values else fn(values)
            rows.append(agg)
    path = a.out/"summary.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/coco"))
    p.add_argument("--attached",type=Path,help="Optional legacy Stage A checkpoint, one seed")
    p.add_argument("--seeds",type=int,choices=range(5),nargs="+",default=[0])
    p.add_argument("--benchmarks",nargs="+",choices=DATASETS,default=DATASETS[:4])
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--text",type=Path,help="Optional MPNet cache root, one subdirectory per dataset")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--max-images",dest="limit",type=int,default=0)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--chunk",type=int,default=30)
    p.add_argument("--norm",choices=["l2","raw"])
    p.add_argument("--check",action="store_true",help="Verify checkpoints only")
    a = p.parse_args()
    if (a.attached and len(a.seeds)!=1) or len(set(a.seeds))!=len(a.seeds) or (
            min(a.batch,a.chunk)<1 or a.limit<0 or len(a.benchmarks)!=len(set(a.benchmarks))):
        p.error("Invalid seed list, benchmarks or limits. Attached checkpoints take one seed.")
    a.vision = "dinov2_b448_reg" if a.attached else "dinov2_b"
    a.backbone = "dinov2_vitb14_reg" if a.attached else "dinov2_vitb14"
    a.norm = a.norm or ("raw" if a.attached else "l2")
    a.out = Path("outputs/global_dense")/f"{a.vision}_{a.norm}"/(
        f"smoke_{a.limit}" if a.limit else "full")
    models = {k:load_model(a.attached or a.root/f"seed_{k:02d}/anchors_0000/model.pt",
                           k,a.vision) for k in a.seeds}
    if a.check:
        return
    a.device = torch.device(a.device)
    if a.device.type == "cuda":
        torch.cuda.set_device(a.device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    encoder = DINOv2Reg(a.device,model_name=a.backbone)
    rows = []
    for ds in a.benchmarks:
        rows.extend(evaluate(a,ds,models,encoder))
    summarize(a,rows)


if __name__ == "__main__":
    main()
