# E2-V2-T3: Dual-Encoder Attention ConsensusAlign

## Scope and protocol

Minimal additive extension of E2-T3 in `Ocean-kang/MultiViewSeg` main (`4387171b52a38442eef3ec57ded41088e0380bbb`, inspected 2026-12-15). Server directory stays `~/code/oymk/ConsensusAlign`. ZIP adds only `src/ovss/attention_consensus/e2_v2_t3/`; no upstream files or data overwritten, no GitHub writes.

- DINOv2-B/14-Reg + DINOv3-B/16 LVD1689M, frozen, 448px, final layer's 12 heads each. One head view is a 768-D L2-normalized CLS-attention-pooled **final patch feature**, not a 64-D value vector. DINOv3 hook recomputes QKV and applies actual RoPE from the official last attention module, excludes CLS + 4 storage tokens, and computes patch-only softmax. No full NxN attention matrix.
- The 3 text encoders and 5 raw captions per image are unchanged: MPNet, CLIP ViT-L/14 text, DistilRoBERTa. Reuse the actual E2-T3 manifest/text and class caches; no CLIP vision branch. The original fitting_data uses seed-dependent disjoint halves, zero pairs/anchors; same training row index and order as baseline. Claim unpaired alignment fitting, not vision-free pretraining of CLIP.
- Joint fit: 24 views, concat width 18432, original concat-PCA + one WP bridge, latent 768, uniform weighting, clusters=30, restarts=30, iterations=100, batch=10000. Original `train_consensus.py` saves 72 recovered native maps; no 72 independent fits. DINOv3-only control has 12 views/36 maps.
- Dense inference uses each encoder's own patch features with its 36 maps. Reuse existing E2-T3 DenseScorer via a non-mutating view-order adapter; normalize/center/map/score exactly as baseline. Upsample 32x32 and 28x28 score maps to 448x448; average equally. No new learnable parameters, attention readout or calibration. Existing OVSSPredictor sliding window, dataset remapping, 18 text prompts, confusion metrics and optional PAMR. If PAMR enabled, applied once to fused crop scores, before sliding-window merge.

## Install

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n /path/to/e2_v2_t3.zip -d .
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
S=src/ovss/attention_consensus/e2_v2_t3/run.sh
```

Use a clean local checkout of official DINOv3 (not a Hugging Face Transformers checkpoint). Audited official source revision `6876159a11b4df116f30f667f8c9888617df0751` from https://github.com/facebookresearch/dinov3; pin that revision when possible. The local .pth must be the official `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (request/download through official DINOv3 model access, obey license). No weights shipped; no automatic download or PyTorch upgrade. Example:

```bash
# If not already available, clone outside experiment repository:
git clone https://github.com/facebookresearch/dinov3.git ~/code/oymk/dinov3
git -C ~/code/oymk/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
export DINOV3_REPO="$HOME/code/oymk/dinov3"
export DINOV3_WEIGHTS=/actual/path/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
export CUDA_VISIBLE_DEVICES=0
export DEVICE=cuda:0
bash "$S" check
```

If you already have a compatible clean official checkout, use it directly. The code checks source revision and checkpoint SHA256 and strict-loads model weights; train/val/inference must share them. The check uses a real forward with and without a hook, and checks patch/attention shape and attention normalization. Expected `[1,784,768]`, `[1,12,784]`, `[1,12,768]`. If imports fail (e.g. official DINOv3 needs a newer torch/Python or other dependency), do not break the original environment by upgrading blindly. Clone the conda environment first or use a compatible environment for DINOv3 extraction/eval; CPU training can stay in existing ConsensusAlign environment. Check `python -c 'import torch; print(torch.__version__,torch.cuda.is_available())'`.

## 1. Data paths and extraction

Existing files required, from original E2/E2-T3:

```
data/ovss/attention_consensus/{train,val}/{train,val}_index.json
configs/attention_consensus_e2_t3/{train,val}/e2_t3.json
outputs/ah_consensusalign_multiview/e2_t3/text/<benchmark>/{mpnet,clip_vitl14,distilroberta}.pt
```

Original manifests reference twelve head tensors, three [N,5,768] text tensors, and sidecars. Use the exact original index (no reindex, caption regeneration, data copies or row-order guessing). `BASE` must refer to its train/val directory. To locate images:

```bash
find -L data -type d \( -name train2014 -o -name val2014 \) -print
# replace paths below with your actual image directories, not annotation folders
export COCO_TRAIN_ROOT=/actual/path/train2014
export COCO_VAL_ROOT=/actual/path/val2014
export BATCH_IMAGES=8
bash "$S" extract
bash "$S" prepare
```

`SPLITS='train'` or `SPLITS='val'` can run separately. Existing complete caches are verified and reused, partial shards resume with the **same** batch size/checkpoint/index. For a new batch size or different checkpoint after partial extraction, select a fresh `VISUAL_ROOT`, `MANIFEST_ROOT`, `OUT_ROOT`; do not overwrite old caches. One writer per output root. Extraction stores 12 separate FP16 tensors and identity sidecars for each split. Train cache ~1.42 GiB; allow additional temporary shards and validation cache. Manifest creation strictly validates original view names, caption IDs, row IDs, index hash, expected tensor shapes and DINOv3 identity. The new manifests are `joint.json` and `v3.json`; immutable once written. If an existing E2-T3 manifest is missing, use the original `e2_t3/run.sh prepare` after checking paths (not a new index). If local metadata differs, fix the provenance or regenerate with original extractor; do not bypass validations.

## 2. Train and alignment

```bash
SEED_INDICES=0 TRAIN_ARMS=joint bash "$S" train
SEED_INDICES=0 TRAIN_ARMS=joint bash "$S" alignment
```

Training is the unchanged original CPU WP/concat-PCA, not GPU training. At N=41391 visual fitting rows, 18432 float32 columns, one concat matrix is about 2.84 GiB. Full SVD creates multiple additional arrays and workspace, so peak memory/time may be much higher; avoid simultaneous fits and use `/usr/bin/time -v` or `free -h` to monitor. `WP_WORKERS` and `WP_THREADS` default to 4 as baseline. No approximation or dimensionality reduction change was introduced. A completed model/run/native index is skipped; an incomplete training checkpoint is not overwritten. Use a fresh output root for changed settings. Alignment reports all 72 (or 36) native maps, not a fused similarity matrix, same paired validation as baseline. It checks DINOv3 train/val identity and view sets before calling the original evaluator.

## 3. OVSS

Default class root is the existing E2-T3 output `text/` directory, reused without regeneration. If missing for a dataset, `classes` explicitly generates all 3 in an empty destination and skips complete caches. For a partial or different class cache, select a new CLASS_ROOT and regenerate the required benchmarks; compare identical class prompts and prototypes with baseline.

```bash
BENCHMARKS=voc20 bash "$S" classes # only if missing; complete caches skipped
SEED_INDICES=0 MODES=joint BENCHMARKS=voc20 MAX_IMAGES=10 PAMR=0 CROP_BATCH_SIZE=2 bash "$S" ovss
SEED_INDICES=0 MODES=joint BENCHMARKS='voc20 context59 coco_stuff171 ade150 cityscapes voc21 context60' MAX_IMAGES=0 PAMR=0 CROP_BATCH_SIZE=2 bash "$S" ovss
SEED_INDICES=0 bash "$S" summary
```

Default `CROP_BATCH_SIZE=4` matches baseline; reduce to 2 or 1 if necessary, especially for COCO-Stuff and PAMR. Default `PAMR=0`, same background prototype policy as E2-T3. `BG_THRESHOLD` can be set for V21/C60 if that is the exact baseline setting. `PAMR=1` and thresholds get independent output filenames. `SKIP_EXISTING=1` resumes existing eval JSONs; only use with unchanged configs/checkpoints. Smoke files are excluded from summary. Label configs reused without changes; ensure local COCO-Stuff171 label remapping is the same corrected version used in baseline. No threshold tuning using test labels.

## 4. Ablations (only one more fit)

| Experiment | TRAIN_ARMS | MODES | Readout |
|---|---|---|---|
| A0 baseline | existing E2-T3 | existing E2-T3 | DINOv2 | 
| A1 V3-only | v3 | v3 | DINOv3 | 
| A2 independent ensemble | v3 + existing E2-T3 | ensemble | both independent checkpoints | 
| A3 joint V2 | joint | joint_v2 | V2 maps from joint fit | 
| A4 joint V3 | joint | joint_v3 | V3 maps from joint fit | 
| A5 joint full | joint | joint | both from joint fit |

```bash
SEED_INDICES=0 TRAIN_ARMS=v3 bash "$S" train
SEED_INDICES=0 TRAIN_ARMS=v3 bash "$S" alignment
SEED_INDICES=0 MODES='v3 ensemble joint_v2 joint_v3' PAMR=0 CROP_BATCH_SIZE=2 bash "$S" ovss
SEED_INDICES=0 bash "$S" summary
```

`ensemble` loads the original E2-T3 seed checkpoint and the standalone V3 checkpoint. It verifies their seed, disjoint split row indices and index hash. Both get the same class tensors. Main scientific comparison `joint` vs `ensemble` tests the value of joint training; `joint_v2` vs baseline V2 tests whether mapping improves without V3 dense inference. Different raw score distributions may affect fusion; do not tune weights using test labels.

## 5. Five seeds

```bash
export SEED_INDICES='0 1 2 3 4'
TRAIN_ARMS='joint v3' bash "$S" train
TRAIN_ARMS='joint v3' bash "$S" alignment
MODES='joint joint_v2 joint_v3 v3 ensemble' PAMR=0 CROP_BATCH_SIZE=2 SKIP_EXISTING=1 bash "$S" ovss
bash "$S" summary
# optional PAMR comparison (keep same baseline protocol):
MODES=joint PAMR=1 CROP_BATCH_SIZE=1 SKIP_EXISTING=1 bash "$S" ovss
bash "$S" summary
```

Original baseline files must exist for ensemble/paired deltas. To run main experiment only, set `TRAIN_ARMS=joint MODES=joint`. Summary reports per-arm encoder/text group means, seed mean and sample std, 5/2/7 dataset means only when each group is complete for a seed, and seed-matched OVSS deltas for identical result filename suffixes. `n` may be less than requested seeds. Missing baseline/v3 alignment paths are listed even if those controls were intentionally not run. It does not certify that baseline evaluation settings are identical; verify actual configs, background thresholds and dataset versions.

## Outputs

```
data/ovss/attention_consensus_e2_v2_t3/{train,val}/dinov3/head00.pt ... head11.pt (+ .meta.json)
configs/attention_consensus_e2_v2_t3/{train,val}/{joint,v3}.json
outputs/ah_consensusalign_multiview/e2_v2_t3/
    joint/seed_0/{model.pt,run.json,config.json,history.json,native_mappings/,alignment.json}
    v3/seed_0/...
    eval/{joint,joint_v2,joint_v3,v3,ensemble}/seed_0/<dataset>_dense.json
    logs/*.log
    summary.json
```

Knobs: `BASE BASE_MANIFEST_ROOT BASE_OUT_ROOT CLASS_ROOT VISUAL_ROOT MANIFEST_ROOT OUT_ROOT DEVICE DINOV3_REPO DINOV3_WEIGHTS COCO_TRAIN_ROOT COCO_VAL_ROOT BATCH_IMAGES WORKERS SPLITS SEED_INDICES TRAIN_ARMS MODES WP_WORKERS WP_THREADS BLOCK_SIZE BENCHMARKS DATA_ROOT MAX_IMAGES CROP_BATCH_SIZE PAMR BG_THRESHOLD SKIP_EXISTING`. No old source file is modified. Inference and alignment use the original trainer's recorded manifest path (retain the manifests at their server paths).

## Verification and limitations

```bash
python -m compileall -q src/ovss/attention_consensus/e2_v2_t3
bash -n "$S"
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2 python -m unittest discover -s src/ovss/attention_consensus/e2_v2_t3/tests -v
```

See `VERIFICATION.txt`. Synthetic CPU tests verify patch-only attention matches renormalized full-attention reference including RoPE, missing RoPE rejection, non-mutating model view restriction, correct branch routing and fusion across 32x32/28x28 grids. No real checkpoints, COCO data, CUDA, full WP or actual OVSS were run in packaging environment. Real preflight `check` and 10-image smoke test on server are required. The official DINOv3 code may require a newer PyTorch than your existing environment; no automatic environment change is made. No performance result is claimed.
