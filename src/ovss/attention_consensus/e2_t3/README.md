# E2-T3: Attention ConsensusAlign + 3 Text Encoders

## Protocol

DINOv2 ViT-B/14-Reg (448) twelve final-layer attention-pooled visual views stay unchanged. Text views: `mpnet` (sentence-transformers/all-mpnet-base-v2), `clip_vitl14` (openai/clip-vit-large-patch14), `distilroberta` (sentence-transformers/all-distilroberta-v1). All use exactly the five raw COCO captions in the existing E2 index. For each encoder retain `[N,5,768]` FP16; original `consensusalign.data.load_features()` reduces them (L2 each, mean, L2), one 768-D row per encoder. The original trainer fits one concat-PCA + WP bridge, latent 768, 30 clusters/restarts, batch 10000, 100 iterations, uniform weighting, workers/threads 4, seed indices 0–4, num_pairs=0/anchors=None. Same disjoint halves per seed as E2 with the same index. There are 36 recovered native interfaces, not 36 separate fitted bridges.

CLIP uses only `CLIPTextModelWithProjection`, EOS pooling + trained projection (768, max 77 tokens). Do not use mean pooling or the 512-D CLIP-B/16 embeddings. No CLIP image features, paired COCO loss, teacher or alignment anchors. CLIP has prior paired vision-language pretraining, so claim **unpaired alignment fitting**, not fully vision-free language pretraining. Relative to E2-C3, averaging 5 instead of using 3 independent captions is another factor. To isolate encoder diversity, a matched caption-set control (3 encoders, same 3 captions averaged each) is recommended separately; it is not implemented in this minimal package.

## Placement and environment

ZIP paths start at `src/`; unzip from your ConsensusAlign repository root (not the conda environment directory). No existing files overwritten. Audited public repo main tree `68f23767f6df94af09b74d5ef7bc7905a9f19ba9` on 2026-12-13. The previous multiview extension was not present on the inspected main branch; this add-on directly imports the public E2 core training, data, class prompt, DINO and evaluation interfaces and follows the previously described equal-score fusion. It cannot guarantee byte-for-byte compatibility with an unpublished local multiview implementation.

```bash
cd ~/code/oymk/ConsensusAlign  # actual repo root
conda activate /home/master/software/oymk/consensusalign
unzip -n /path/to/attention_consensusalign_e2_t3.zip -d .
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -c 'from transformers import CLIPTextModelWithProjection, CLIPTokenizer; print("CLIP OK")'
```

Existing torch/torchvision/transformers/Pillow/tqdm environment should suffice; no package upgrade or torch reinstall is required by this add-on. Hugging Face checkpoints need to be cached or accessible to the server. If transformers is missing the CLIP class, resolve that dependency in your existing conda environment before launching.

## Prepare (train and validation)

```bash
S=src/ovss/attention_consensus/e2_t3/run.sh
export DEVICE=cuda:2
export BASE=data/ovss/attention_consensus
export BATCH_IMAGES=16
bash "$S" prepare
```

Expected original E2 paths, for both `train` and `val`:

```
$BASE/train/train_index.json
$BASE/train/features/head00.pt ... head11.pt  (each .meta.json required)
$BASE/train/features/mpnet_captions.pt         (with .meta.json, optional; missing -> extract new cache)
$BASE/val/val_index.json
$BASE/val/features/head00.pt ... head11.pt
$BASE/val/features/mpnet_captions.pt
```

`BASE` is configurable; if your original feature directory structure differs, run the individual commands below. **Do not rebuild the index unnecessarily:** its exact order, SHA and caption IDs determine the original split and row identity. If validation heads are missing, first use the original E2 `run_extract.sh` with SPLIT=val and actual COCO paths. This add-on does not extract visual features. It fails rather than guessing row alignment from tensor size. Existing MPNet tensors are reused only after metadata checks; if incompatible, generate a new cache using the exact index. CLIP and RoBERTa caches use independent paths. CLIP supports shard resume with the same batch size. For changed config use a new TEXT_ROOT or invoke the explicit extract command with `--overwrite` (never overwrite existing E2 cache). Original extractor used for RoBERTa also supports `--overwrite` and shard resume. Use a single writer per output path.

```bash
# Equivalent manual prepare for train; replace paths/split for val.
M=ovss.attention_consensus
T=$M.e2_t3
D=$BASE/train
O=data/ovss/attention_consensus_e2_t3/train
python -m "$T.extract_clip" --image-index "$D/train_index.json" --out "$O/clip_vitl14_captions.pt" --device "$DEVICE" --batch-images 16
python -m "$M.extraction.extract_mpnet_captions" --image-index "$D/train_index.json" --out "$O/distilroberta_captions.pt" --model-name sentence-transformers/all-distilroberta-v1 --device "$DEVICE" --batch-images 16 --max-length 128
python -m "$T.build_manifest" --image-index "$D/train_index.json" --heads-dir "$D/features" --mpnet "$D/features/mpnet_captions.pt" --clip "$O/clip_vitl14_captions.pt" --distilroberta "$O/distilroberta_captions.pt" --out configs/attention_consensus_e2_t3/train/e2_t3.json
```

## Fit / evaluate

```bash
SEED_INDICES=0 bash "$S" train
SEED_INDICES=0 bash "$S" alignment
BENCHMARKS=voc20 bash "$S" classes
BENCHMARKS=voc20 MAX_IMAGES=10 SEED_INDICES=0 bash "$S" ovss
# Full evaluation:
bash "$S" classes
SEED_INDICES=0 bash "$S" ovss
SEED_INDICES=0 bash "$S" summary
# After verifying seed 0:
export SEED_INDICES='0 1 2 3 4'
bash "$S" train
bash "$S" alignment
bash "$S" ovss
bash "$S" summary
```

`alignment` is the original E2 paired validation evaluator and computes 36 native-map FOSCTTM / Mean Rank / bidirectional Recall@1/5/10. FOSCTTM and Mean Rank use normalized 5-caption means, retrieval uses all five original captions for each encoder. It may be expensive on full COCO validation (36 maps, CPU evaluation). `BLOCK_SIZE` controls memory, not metric. `summary` reports arithmetic mean of 36 native-map metrics per seed, per-encoder means of 12 maps, then seed means and sample std (null for a single seed). This is NOT the metric of a fused score matrix. C3 uses individual captions, so report text target and retrieval granularity when comparing. Compare the MPNet subset as an additional diagnostic, not as a guarantee of identical evaluation targets. If local E2-C3 used a different evaluation aggregation, rerun on a common protocol before claiming gains.

OVSS uses same 18 class prompts from `ovss.encode_text`, one prototype set per encoder, one DINO forward per crop, 36 independent centered/native cosine scores and arithmetic score average; no averaging of weights or prototypes across encoder spaces. Original sliding-window geometry and dataset remap/confusion functions are reused. PAMR and attention cleaning off; no tau/head-softmax (matches previously described multiview equal fusion, not original E2 class-conditioned softmax). The smoke output is named `_smoke_10.json` and excluded from summary. Dataset configs use public `voc20.json`, `context59.local.json`, `coco_stuff171.local.json`, `ade150.local.json`. Verify paths and especially COCO-Stuff label mapping against actual masks and C3 config before interpreting mIoU; this add-on does not silently correct mapping. If data configs differ, invoke the eval module with your verified config.

```bash
# Example direct eval command with custom dataset config
python -m ovss.attention_consensus.e2_t3.evaluate_ovss \
  --model outputs/ah_consensusalign_multiview/e2_t3/seed_0/model.pt \
  --text-dir outputs/ah_consensusalign_multiview/e2_t3/text/voc20 \
  --dataset-config src/ovss/configs/voc20.json --data-root data \
  --device cuda:2 --crop-batch-size 4 \
  --out outputs/ah_consensusalign_multiview/e2_t3/seed_0/voc20_dense.json
```

## Outputs and knobs

```
data/ovss/attention_consensus_e2_t3/{train,val}/  # new text tensors and sidecars
configs/attention_consensus_e2_t3/{train,val}/e2_t3.json
outputs/ah_consensusalign_multiview/e2_t3/
  logs/*.log
  text/<dataset>/{mpnet,clip_vitl14,distilroberta}.pt (+ sidecars)
  seed_0/{model.pt,config.json,run.json,history.json,native_mappings/,alignment.json,*_dense.json}
  summary.json
```

Environment: BASE, TEXT_ROOT, MANIFEST_ROOT, OUT_ROOT, DEVICE, BATCH_IMAGES, SPLITS, SEED_INDICES, WP_WORKERS, WP_THREADS, BLOCK_SIZE, BENCHMARKS, DATA_ROOT, MAX_IMAGES, CROP_BATCH_SIZE. Train skips completed model/run/map-index triples. For changed settings use a new OUT_ROOT or explicitly invoke original trainer with `--overwrite`; incomplete runs with model.pt stop rather than overwrite. `summary` includes only available seeds/results (check `n`); it is not a missing-run detector. No hidden optimizer changes. Train on CPU (original WP), extraction/OVSS on chosen CUDA device.

Additional new storage: two 5-caption FP16 arrays at 82,783 rows ≈1.18 GiB (train), plus validation and temporary shards. Peak RAM is higher because PCA/SVD of 12-head concatenation and original WP are unchanged. Start with BATCH_IMAGES=16 or smaller on 4090D, CROP_BATCH_SIZE=4 or smaller if necessary. No actual runtime/VRAM guarantee without target-server measurements.

## Verification

```bash
python -m compileall -q src/ovss/attention_consensus/e2_t3
bash -n src/ovss/attention_consensus/e2_t3/run.sh
PYTHONPATH="$PWD/src" python -m unittest discover -s src/ovss/attention_consensus/e2_t3/tests -v
```

Local checks on the delivered files: see `VERIFICATION.txt`. Full COCO feature extraction, actual Transformers checkpoint loading, CUDA, WP fitting and real-data segmentation are not executed in the packaging environment. No changes pushed to GitHub.
