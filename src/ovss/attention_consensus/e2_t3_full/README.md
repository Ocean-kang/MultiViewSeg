# E2-T3-Full: full-corpus unpaired fitting

## Scope

Based on the E2-T3 implementation inspected on `Ocean-kang/MultiViewSeg` (`main`), especially `e2_t3/run.sh`, `e2_t3/build_manifest.py`, `training/train_consensus.py`, `consensusalign/data.py`, `core.py` and `_wp/wasserstein_procrustes.py`. This is an add-on, not a fork of the algorithm. No existing source files are replaced; no dependency or GitHub change is required.

- **Full (default):** 82,783 COCO14 train images and the same 82,783 caption groups. Independent seeded permutations across modalities; a common order across all views within a modality. No cross-modal pairs or anchors enter `ConsensusAlign.fit`.
- 12 DINOv2 ViT-B/14-Reg attention-pooled views, MPNet + CLIP ViT-L/14 text + DistilRoBERTa, each with the five original cached captions per scene. Original `load_features` normalizes/reduces to 768-D. The index retains the first five by annotation ID for images with extras, exactly as baseline. Full means all **training scenes**, not train+val, and not all captions treated as independent instances.
- Original concat-PCA, WP bridge, 36 recovered native maps, dense readout, prompt encoders, equal score fusion, PAMR and evaluation/summary code are reused. WP batch size 10,000; it samples batches from full pools, not 82,783 rows in every refinement step. Full features enter pool PCA and native factor estimation; WP readout uses randomized matching blocks.
- The source manifest remains `layout: paired-corpus` because existing feature caches and validation metadata use this storage layout. The new trainer does not call the half-splitting `fitting_data` or the old `make_unpaired_split`. It validates the cache identities, then indexes using independent modality permutations and passes only feature tensors to the original fitter with `anchors=None`. The original true indices are not stored in the new checkpoint. Reproducible seeds and source manifest paths are retained, so this is no-pair **fitting**, not cryptographic removal of all provenance. Prior CLIP pretraining is unchanged.
- Optional equal-size `half` controls: both sides floor(N/2); keep visual membership fixed for a given seed, select specified text membership overlap. The original disjoint baseline is left intact (41,391/41,392 for odd N); half overlap=0 is a controlled equal-size version, not bit-identical to old baseline.

## Installation

ZIP starts with `src/`. Copy to your server, unzip from the actual repo root, not the environment:

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n /path/to/e2_t3_full.zip -d .
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
S=src/ovss/attention_consensus/e2_t3_full/run.sh
python -m compileall -q src/ovss/attention_consensus/e2_t3_full
bash -n "$S"
python -m unittest discover -s src/ovss/attention_consensus/e2_t3_full/tests -v
```

## Prepare: reuse caches

Existing original E2-T3 manifests are expected:

```text
configs/attention_consensus_e2_t3/train/e2_t3.json
configs/attention_consensus_e2_t3/val/e2_t3.json
```

```bash
bash "$S" prepare
```

This validates train cache metadata/shape, count=82,783, and separate paired validation identity (no overlapping IDs). It does not run extraction or training. If only training is needed, `bash "$S" check` checks train. `MANIFEST_ROOT` can point to your existing custom manifest root. If manifests are missing but original E2 heads and index exist, use the existing preparation flow:

```bash
CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 BATCH_IMAGES=16 bash "$S" extract
bash "$S" prepare
```

`extract` delegates to original E2-T3 `prepare`; it uses original `BASE`, `TEXT_ROOT`, `MANIFEST_ROOT`, `SPLITS` and existing cache configuration checks. It does not extract missing DINO head caches; use original E2 extraction first if those are missing. Do not blindly rebuild the index, as it fixes row/caption identity. If local data is not 82,783 scenes, stop and verify the COCO14 train annotation and cache; `EXPECTED_IMAGES` is an explicit override for a deliberately nonstandard corpus/testing only (use a separate OUT_ROOT, do not report it as full COCO14).

## Fit seed 0, then evaluate

```bash
export SEED_INDICES=0
export CUDA_VISIBLE_DEVICES=0
export DEVICE=cuda:0
bash "$S" train
# Paired validation only (all 36 maps):
bash "$S" alignment
# Minimal segmentation smoke:
BENCHMARKS=voc20 bash "$S" classes
BENCHMARKS=voc20 MAX_IMAGES=10 PAMR=0 bash "$S" ovss
# Seven benchmark evaluation:
bash "$S" classes
PAMR=0 bash "$S" ovss
PAMR=1 bash "$S" ovss
bash "$S" summary
```

Training is CPU-based, just as the baseline, and retains the original hyperparameters (latent 768, uniform weighting, clusters=30, restarts=30, batch=10000, iterations=100, workers/threads=4). `CUDA_VISIBLE_DEVICES` and `DEVICE` control extraction/classes/OVSS, not the CPU WP solver. Set `WP_WORKERS`, `WP_THREADS` only if needed. Full visual concat alone is ~2.84 GiB float32; full exact SVD has substantially higher peak host memory and runtime (not measured here). Check `free -h`, available disk and CPU resources; start one fit at a time. If CPU OOM, do not silently truncate the dataset or switch to approximate PCA in the main comparison. A changed solver budget is a separate ablation.

## Five seeds

```bash
export SEED_INDICES='0 1 2 3 4'
bash "$S" train
bash "$S" alignment
bash "$S" classes
PAMR=0 SKIP_EXISTING=1 bash "$S" ovss
PAMR=1 SKIP_EXISTING=1 bash "$S" ovss
bash "$S" summary
```

Completed fits with matching run identity and all mapping files skip; different/incomplete fits fail and require a new OUT_ROOT. No automatic destructive overwrite. Do not run concurrent fits into the same directory. `SKIP_EXISTING` is the original OVSS option; only use it for results produced with unchanged configs, data and model. Default benchmark list: voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60. Existing local dataset configs and background threshold behavior remain unchanged.

## Controlled comparisons (optional)

```bash
MODE=half OVERLAP_RATIO=0.0 bash "$S" train
MODE=half OVERLAP_RATIO=1.0 bash "$S" train
MODE=half OVERLAP_RATIO=0.5 bash "$S" train
# Same MODE and OVERLAP_RATIO for each later stage:
MODE=half OVERLAP_RATIO=1.0 bash "$S" alignment
MODE=half OVERLAP_RATIO=1.0 bash "$S" classes
MODE=half OVERLAP_RATIO=1.0 PAMR=0 bash "$S" ovss
MODE=half OVERLAP_RATIO=1.0 bash "$S" summary
```

Use fixed seeds, common validation, identical OVSS configs/hyperparameters, and compare half O0 vs O1 (overlap effect at equal size), O1 vs Full (size effect at full overlap). Intermediate 0.25/0.5/0.75 ratios are supported; actual overlap counts are rounded to nearest integer and reported. No training or checkpoint selection uses paired validation outcomes.

## Artifacts

```text
outputs/ah_consensusalign_multiview/e2_t3_full/
  logs/check_seed_0.log
  logs/train_seed_0.log
  seed_0/model.pt
  seed_0/config.json
  seed_0/history.json
  seed_0/run.json
  seed_0/native_mappings/index.json
  seed_0/native_mappings/*.pt  # 36
  seed_0/alignment.json
  seed_0/*_dense.json
  seed_0/*_dense_pamr.json
  text/<benchmark>/...
  summary.json
```

Half arms use `e2_t3_half_o0.0`, `e2_t3_half_o1.0`, etc. Set OUT_ROOT explicitly for a fresh run; never reuse an output root across arms. A successful full run has `vision_train_images=82783`, `text_train_images=82783`, `intersection=82783`, `overlap_ratio=1.0`, `num_pairs=0`, `anchors=0`, `strict_unpaired=false` (meaning not disjoint), `unpaired_supervision=true` in `run.json`. It does not mean paired supervision was enabled. Summary uses the existing arithmetic mean of per-map alignment metrics, not fused retrieval; OVSS uses fused native scores. Summary only includes available seeds; inspect `n` before reporting.

## Verification limits

Local CPU synthetic protocol tests (including full N=82,783 permutations, equal-size controls, deterministic seeds, invalid configurations and mocked feature-loader contract) passed; syntax compilation and shell syntax passed. Source interfaces inspected through GitHub. No real COCO cache, CUDA, full WP fitting or real-data OVSS executed here; the server checkout may differ from the inspected main branch. No repository files were uploaded or modified remotely.
