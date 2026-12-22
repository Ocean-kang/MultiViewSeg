"""One frozen encoder for all seeds. Keep class chunks aligned with PAMR."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from consensusalign.core import ConsensusAlign
from ovss.common import resolve_classes, resolve_data_path
from ovss.dino_backend import DINOv2Reg
from ovss.evaluate import load_split, remap_mask, update_confusion
from ovss.inference import IMAGENET_MEAN, IMAGENET_STD
from ..common import read_json, write_json
from ..e2_t3.dense_mapping import DenseScorer, make_predictor
from ..e2_t3.encoders import MODELS
from .scorer import Scorer


class Timer:
    def __init__(self, a):
        self.enabled = a.profile
        self.device = a.device
        self.times = defaultdict(float)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        self.sync()
        start = time.perf_counter()
        yield
        self.sync()
        self.times[name] += time.perf_counter() - start


def windows(image):
    # Match OVSSPredictor.predict_image: height <= 448, hence a single row.
    w, h = image.size
    scale = min(2048 / w, 448 / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    im = image.resize((rw, rh), resample=Image.Resampling.BICUBIC)
    x = TF.normalize(TF.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)
    last = max(0, rw - 448)
    x = F.pad(x, (0, max(0, 448-rw), 0, 448-rh))
    starts = list(range(0, last+1, 224))
    if starts[-1] != last:
        starts.append(last)
    return torch.stack([x[:, :, j:j+448] for j in starts]), starts, (rh, rw)


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def merge_logits(logits, crops, starts, hw, original, chunk, refiner, threshold):
    # logits [crops, classes, 32, 32]. Only the current class chunk is upsampled.
    rh, rw = hw
    count = logits.new_zeros(1, 1, max(448, rw))
    for j in starts:
        count[..., j:j+448] += 1
    best = labels = None
    for c in range(0, logits.shape[1], chunk):
        part = resize(logits[:, c:c+chunk], (448, 448))
        if refiner is not None:
            part = refiner(crops, part)
        merged = part.new_zeros(part.shape[1], 448, max(448, rw))
        for score, j in zip(part, starts):
            merged[..., j:j+448] += score
        merged.div_(count)
        up = resize(merged[None, :, :rh, :rw], original)[0]
        if c == 0 and threshold is not None:
            up[0] = threshold
        val, ids = up.max(0)
        if best is None:
            best, labels = val, ids
        else:
            # Strict comparison reproduces argmax's first-index tie rule.
            labels = torch.where(val > best, ids + c, labels)
            best = torch.maximum(val, best)
        del up, merged, part, score
    return labels.to(torch.uint8 if logits.shape[1] <= 256 else torch.int32).cpu().numpy()


def files(a, cfg):
    images = resolve_data_path(a.data, cfg["image_dir"])
    masks = resolve_data_path(a.data, cfg["mask_dir"])
    split = resolve_data_path(a.data, cfg.get("split_file"))
    ie, me = cfg.get("image_ext", ".jpg"), cfg.get("mask_ext", ".png")
    if cfg.get("recursive"):
        if split is not None:
            raise ValueError("Recursive dataset cannot use split_file")
        stems = sorted(str(f.relative_to(images))[:-len(ie)] for f in images.rglob("*"+ie)
                       if f.is_file())
    else:
        stems = load_split(split, images, ie)
    if not stems:
        raise ValueError(f"No images in {images}")
    return [(images/(s+ie), masks/(s+me)) for s in stems[:a.limit or None]]


def samples(pairs, cfg, n, prefetch):
    """Bound prefetch to one decoded image + mask, with no CUDA state in workers."""
    def read(pair):
        ip, mp = pair
        with Image.open(ip) as im:
            image = im.convert("RGB")
        with Image.open(mp) as mask:
            gt = remap_mask(np.asarray(mask), cfg, n)
        if gt.shape != (image.height, image.width):
            raise ValueError(f"Ground truth size mismatch for {ip}")
        return image, gt

    if not prefetch:
        yield from map(read, pairs)
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read, pairs[0])
        for pair in pairs[1:]:
            item = pending.result()
            pending = pool.submit(read, pair)
            yield item
        yield pending.result()


def prototypes(folder, classes):
    result = {}
    for name, model in MODELS.items():
        p = folder / f"{name}.pt"
        meta = read_json(str(p)+".meta.json")
        if meta.get("classes") != classes or meta.get("model_name") != model:
            raise ValueError(f"Prototype metadata mismatch: {p}")
        result[name] = torch.load(p, map_location="cpu", weights_only=True)
        if result[name].shape != (len(classes), 768):
            raise ValueError(f"Invalid shape: {p}")
    return result


def metrics(conf, classes):
    tp = np.diag(conf[:, :-1]).astype(float)
    union = conf.sum(1) + conf[:, :-1].sum(0) - tp
    if not union.any():
        raise ValueError("No evaluable pixels")
    iou = np.divide(tp, union, out=np.full(len(classes), np.nan), where=union > 0)
    return dict(mIoU=float(np.nanmean(iou)*100), pixel_accuracy=100*float(tp.sum()/conf.sum()),
                class_iou={k: float(v*100) if np.isfinite(v) else None for k,v in zip(classes,iou)},
                confusion_matrix_with_oos_column=conf.tolist())


def baseline(predictor, scorer, image, a, threshold):
    predictor.scorer = scorer
    s = predictor.predict_image(image, attention_weight=0, crop_batch_size=a.batch)
    if threshold is not None:
        s[0] = threshold
    return s.argmax(0).numpy()


@torch.inference_mode()
def evaluate(a, ds, cfg_path, targets):
    cfg = read_json(cfg_path)
    classes = resolve_classes(cfg, cfg_path)
    n = len(classes)
    threshold = a.bg if ds in ("voc21", "context60") else None
    if threshold is not None and (classes[0] != "background" or not -1 <= threshold <= 1):
        raise ValueError("Expected class 0 background and a threshold in [-1,1]")
    proto = prototypes(a.source/"text"/ds, classes)
    pairs = files(a, cfg)
    ignore = int(cfg.get("ignore_index", 255))
    conf = {k: np.zeros((n, n+1), dtype=np.int64) for k in targets}
    ref_conf = {k: np.zeros_like(v) for k,v in conf.items()}
    mismatches = defaultdict(int)
    stats = Timer(a)
    if a.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(a.device)
    models = {k: a.source/f"seed_{k}/model.pt" for k in targets}
    refs, scorers = {}, {}
    if a.verify or a.mode == "reference":
        first = next(iter(models))
        oracle = make_predictor(models[first], proto, a.device, pamr=a.pamr)
        encoder = oracle.encoder
        refs[first] = oracle.scorer
        for k in list(models)[1:]:
            refs[k] = DenseScorer(ConsensusAlign.load(models[k]), proto, a.device)
    else:
        encoder = DINOv2Reg(a.device, model_name="dinov2_vitb14_reg")
    if a.mode != "reference":
        for k, path in models.items():
            scorers[k] = Scorer(ConsensusAlign.load(path), proto, a.device, a.mode)
    refiner = None
    if a.pamr:
        from ..e2_t3.refine import CropPAMR
        refiner = CropPAMR(a.device)
    pixels = num_crops = 0
    stats.sync()
    start = time.perf_counter()
    items = samples(pairs, cfg, n, a.prefetch)
    for image, gt in tqdm(items, total=len(pairs), desc=f"{ds} seeds {list(targets)}"):
        pixels += gt.size
        if scorers:
            with stats.measure("preprocess"):
                crops, starts, hw = windows(image)
                crops = crops.to(a.device)
                num_crops += len(starts)
            with stats.measure("dino"):
                batches = [encoder.encode(c, need_attention=False)[0] for c in crops.split(a.batch)]
            if any(p.shape[1:] != (1024, 768) for p in batches):
                raise ValueError("Expected DINOv2-B/14 reg 448px -> [B,1024,768]")
        for k in targets:
            if k in refs:
                ref = baseline(oracle, refs[k], image, a, threshold)
                update_confusion(ref_conf[k], gt, ref, ignore)
            if scorers:
                with stats.measure("scoring"):
                    z = torch.cat([scorers[k].score(p, a.verify) for p in batches])
                    z = z.transpose(1,2).reshape(-1, n, 32, 32)
                with stats.measure("merge_pamr_argmax"):
                    pred = merge_logits(z, crops, starts, hw, gt.shape, a.chunk, refiner, threshold)
            else:
                pred = ref
            update_confusion(conf[k], gt, pred, ignore)
            if a.verify:
                mismatches[k] += int(np.count_nonzero(pred != ref))
    stats.sync()
    seconds = time.perf_counter()-start
    perf = dict(elapsed_seconds=seconds, images_per_second=len(pairs)/seconds,
                shared_seeds=list(targets), stage_seconds=dict(stats.times),
                crops_per_second=num_crops/seconds if scorers else None,
                peak_allocated_mib=torch.cuda.max_memory_allocated(a.device)/2**20
                if a.device.type == "cuda" else None)
    print("Dataset timing (all requested seeds together)", perf)
    failed = []
    for k, target in targets.items():
        sc = scorers.get(k)
        report = dict(dataset=cfg.get("name", ds), num_images=len(pairs), num_classes=n,
                      model=str(models[k].resolve()), dataset_config=str(cfg_path),
                      readout="dense", fusion="equal_mean_of_36_native_scores", native_maps=36,
                      text_encoders=MODELS, vision_heads=(sc or refs[k]).head_names,
                      attention_weight=0, attention_cleaning="disabled",
                      PAMR="enabled" if a.pamr else "disabled",
                      pamr_params=dict(num_iter=10, dilations=[1,2,4,8,12,24], class_chunk=30,
                                       location="per_crop_before_sliding_window_merge",
                                       score_domain="raw_cosine") if a.pamr else None,
                      background_mode="constant_threshold" if threshold is not None else
                      ("text_prototype" if classes[0]=="background" else "none"),
                      background_threshold=threshold, requested_mode=a.mode,
                      scoring_mode=sc.mode if sc else "reference",
                      orthogonality_error=sc.orth if sc else None,
                      checked_patch_max_error=sc.error if sc else None,
                      **metrics(conf[k], classes), **perf)
        if a.verify:
            base = metrics(ref_conf[k], classes)["mIoU"]
            delta = abs(base-report["mIoU"])
            agreement = 1-mismatches[k]/pixels
            passed = delta <= .01 and agreement >= .9999
            report.update(reference_mIoU=base, abs_mIoU_delta=delta,
                          pixel_agreement=agreement, passed=passed)
            print(f"seed {k}: mIoU delta {delta:.6f}, agreement {agreement:.8f}")
            if not passed:
                failed.append(k)
        write_json(target, report)
        print(k, report["scoring_mode"], "mIoU", report["mIoU"], target)
    if failed:
        raise RuntimeError(f"OVSS verification failed for seeds {failed}")
