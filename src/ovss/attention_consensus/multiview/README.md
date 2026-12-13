# Multi-View Attention ConsensusAlign (E2-C2/C3/C5)

An isolated add-on for `Ocean-kang/ConsensusAlign`. It extends the existing E2 setup from 12 DINOv2 attention-head views + one mean-caption text view to 12 visual views + 2/3/5 independently encoded raw-caption views.

## 1. Non-negotiable design

- **Visual input:** reuse the existing `head00.pt` ... `head11.pt` features produced by `ovss.attention_consensus.extraction.extract_dino_attention`. No DINOv2 feature re-extraction is needed.
- **Text input:** reuse the existing `mpnet_captions.pt` tensor with shape `[N,5,768]`, produced by the existing MPNet extractor from the five original MSCOCO14 captions.
- **Caption views:** `prepare_caption_views.py` applies one deterministic, per-image permutation of the five caption slots, then writes five separate `[N,768]` files. It never averages captions. E2-C2/C3/C5 use the first 2/3/5 files from this same permutation, so C2 is nested in C3 and C3 in C5.
- **Training:** calls the original `consensusalign.data.fitting_data(..., num_pairs=0)` and the original `ConsensusAlign.fit(..., anchors=None)`. The existing `train_consensus.py` is reused unchanged. There is one pooled PCA per modality, one shared WP bridge, and `12 x K` native interfaces exported through the original `model.interface(h,j)` API.
- **Unpaired constraint:** all 12 visual views use one vision row index; all K text views use one text row index; the two image-ID sets are disjoint. The five captions of a text-side image remain entirely on the text side. No image-caption correspondence is passed to fitting.
- **Inference:** each native map uses its own `mean_x`, `mean_y`, and `weight`. Raw DINO patch tokens are transferred through every selected `W_hj`; class similarities are fused by arithmetic mean at score level. No native matrices are averaged.
- **No added trainable module:** no InfoNCE, adapter, MLP, paired loss, attention fusion or PAMR is added.

### One subtle but important distinction

`consensusalign.data.reduce_embeddings()` averages a 3-D caption tensor. The E2-C2/C3/C5 manifests therefore reference five distinct 2-D feature files (`caption_view00.pt` ... `caption_view04.pt`). The manifest never points a text-view key at `[N,5,768]`, so the original loader cannot silently collapse the caption views.

## 2. Placement

From the repository root, extract this archive into the existing `src/ovss/attention_consensus/` directory. The archive contains a top-level `multiview/` folder:

```bash
cd /home/master/software/oymk/consensusalign
unzip -o multiview_attention_consensusalign_e2c5.zip -d src/ovss/attention_consensus/
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

Expected layout:

```text
src/ovss/attention_consensus/
├── extraction/                 # existing E2 extraction code, unchanged
├── training/                   # existing train_consensus.py, unchanged
├── segmentation/               # existing E2 evaluator, unchanged
└── multiview/                  # this isolated add-on
    ├── prepare_caption_views.py
    ├── build_manifests.py
    ├── validate_unpaired.py
    ├── evaluate_alignment.py
    ├── analyze_geometry.py
    ├── dense_mapping.py
    ├── evaluate_ovss.py
    ├── summarize_comparison.py
    ├── configs/
    ├── scripts/
    └── tests/
```

Activate the same Conda environment used for the existing ConsensusAlign/E2 runs:

```bash
conda activate <your-consensusalign-env>
python -m ovss.attention_consensus.multiview.prepare_caption_views --help
```

No changes to `src/consensusalign/`, existing E0/E1/E2 files, `pyproject.toml`, or dependencies are required. The add-on uses the repository's existing PyTorch, NumPy, Transformers, Pillow, tqdm and OVSS dependencies.

## 3. Reuse existing features

Assuming the existing extraction layout:

```text
data/ovss/attention_consensus/train/
├── train_index.json
└── features/
    ├── head00.pt ... head11.pt
    ├── head00.pt.meta.json ... head11.pt.meta.json
    ├── mpnet_captions.pt              # [N,5,768], already extracted
    └── mpnet_captions.pt.meta.json
```

Repeat for `val/`. If these files already exist, do **not** run DINO extraction again. First create the five 2-D caption views:

```bash
export IMAGE_INDEX=data/ovss/attention_consensus/train/train_index.json
export FEATURES_DIR=data/ovss/attention_consensus/train/features
export CAPTION_ORDER_SEED=20261211
bash src/ovss/attention_consensus/multiview/scripts/prepare_caption_views.sh

export IMAGE_INDEX=data/ovss/attention_consensus/val/val_index.json
export FEATURES_DIR=data/ovss/attention_consensus/val/features
bash src/ovss/attention_consensus/multiview/scripts/prepare_caption_views.sh
```

Or invoke the module directly:

```bash
python -m ovss.attention_consensus.multiview.prepare_caption_views \
  --image-index data/ovss/attention_consensus/train/train_index.json \
  --caption-features data/ovss/attention_consensus/train/features/mpnet_captions.pt \
  --out-dir data/ovss/attention_consensus/train/features \
  --seed 20261211
```

The script checks the authoritative image IDs, index hash, caption IDs/order, tensor shape and finite values. It writes:

```text
features/
├── caption_view00.pt ... caption_view04.pt
├── caption_view00.pt.meta.json ... caption_view04.pt.meta.json
├── caption_permutation_seed20261211.json
└── caption_views_manifest.json
```

The permutation seed is independent of the five ConsensusAlign unpaired split seeds. Keep it fixed for all train/validation and C2/C3/C5 comparisons. If the existing MPNet cache is absent, run the repository's original extractor once:

```bash
python -m ovss.attention_consensus.extraction.extract_mpnet_captions \
  --image-index data/ovss/attention_consensus/train/train_index.json \
  --out data/ovss/attention_consensus/train/features/mpnet_captions.pt \
  --device cuda:2
```

This does not require rerunning DINOv2.

## 4. Build C2/C3/C5 manifests

```bash
export TRAIN_INDEX=data/ovss/attention_consensus/train/train_index.json
export TRAIN_FEATURES_DIR=data/ovss/attention_consensus/train/features
export TRAIN_MANIFEST_DIR=configs/attention_consensus/train_multiview
export VAL_INDEX=data/ovss/attention_consensus/val/val_index.json
export VAL_FEATURES_DIR=data/ovss/attention_consensus/val/features
export VAL_MANIFEST_DIR=configs/attention_consensus/val_multiview
bash src/ovss/attention_consensus/multiview/scripts/build_manifests.sh
```

This creates `e2_c2.json`, `e2_c3.json` and `e2_c5.json` in each manifest directory. All manifests use the same 12 visual files, same image row order, same per-image caption permutation and nested text-view selection. The original E2 baseline remains the existing `e2_independent_heads.json` manifest with its five-caption mean representation.

## 5. Validate the strict-unpaired split

Before training, validate each manifest and seed. This explicitly calls the original `fitting_data()` function and checks that its returned indices exactly match the independently reconstructed split:

```bash
for EXP in e2_c2 e2_c3 e2_c5; do
  python -m ovss.attention_consensus.multiview.validate_unpaired \
    --manifest "configs/attention_consensus/train_multiview/${EXP}.json" \
    --seed-index 0 \
    --out "outputs/e2c5/${EXP}/seed_0/unpaired_validation.json"
done
```

Expected summary:

```text
PASS | N=... | vision=... | text=... | intersection=0 | num_pairs=0 | anchors=None | seed=...
```

The validator also rejects any text feature that loads as 3-D, which catches accidental five-caption averaging or a malformed manifest.

## 6. Train E2-C2/C3/C5

The training wrapper reuses the existing `ovss.attention_consensus.training.train_consensus`. It trains all three experiments and defaults to the same five original seed indices used by E2:

```bash
export TRAIN_MANIFEST_DIR=configs/attention_consensus/train_multiview
export OUTPUT_ROOT=outputs/ah_consensusalign_multiview
export SEED_INDICES="0 1 2 3 4"
export WEIGHTING=uniform
export WP_BATCH_SIZE=10000
export WP_ITERATIONS=100
export WP_THREADS=4
export SKIP_EXISTING=1
bash src/ovss/attention_consensus/multiview/scripts/run_train.sh
```

For a first smoke run, use `SEED_INDICES="0"`. The wrapper reads `configs/default.json` for latent dimension, weighting and WP settings; set `CONFIG=/path/to/your.json` to use another config, or override individual fields with environment variables such as `WEIGHTING=uniform`, `WP_BATCH_SIZE=10000` and `WP_ITERATIONS=100`. `uniform` matches the current E2 training default; `agreement` is an optional separate ablation. Keep the same weighting and WP settings for E2, C2, C3 and C5. The original trainer exports one `model.pt` plus `12 x K` native mapping files under `native_mappings/`.

Output layout:

```text
outputs/ah_consensusalign_multiview/
├── e2_c2/seed_0/{model.pt,config.json,run.json,history.json,native_mappings/}
├── e2_c3/seed_0/...
└── e2_c5/seed_0/...
```

`history.json` is stage-level timing, not a fabricated per-iteration loss trace; the upstream WP API does not expose an iteration trace.

## 7. Alignment and retrieval evaluation

Use the matching validation manifests. Validation pairs are allowed for evaluation only, never for fitting:

```bash
export VAL_MANIFEST_DIR=configs/attention_consensus/val_multiview
export OUTPUT_ROOT=outputs/ah_consensusalign_multiview
export SEED_INDICES="0 1 2 3 4"
bash src/ovss/attention_consensus/multiview/scripts/run_alignment_eval.sh
```

Or run one experiment/seed:

```bash
python -m ovss.attention_consensus.multiview.evaluate_alignment \
  --model outputs/ah_consensusalign_multiview/e2_c5/seed_0/model.pt \
  --manifest configs/attention_consensus/val_multiview/e2_c5.json \
  --out outputs/ah_consensusalign_multiview/e2_c5/seed_0/alignment_multiview.json
```

For a directly comparable summary file, also run this evaluator on the existing E2 baseline (use the original E2 validation manifest):

```bash
python -m ovss.attention_consensus.multiview.evaluate_alignment \
  --model outputs/ah_consensusalign/e2_independent_heads/seed_0/model.pt \
  --manifest configs/attention_consensus/val/e2_independent_heads.json \
  --out outputs/ah_consensusalign/e2_independent_heads/seed_0/alignment_multiview.json
```

The evaluator handles the baseline and multi-caption cases differently but explicitly:

- E2 FOSCTTM/MeanRank use the normalized five-caption mean; retrieval uses all five raw caption vectors.
- E2-C2/C3/C5 FOSCTTM/MeanRank are computed per caption view and averaged over all native visual-text interfaces.
- Multi-view retrieval concatenates the selected caption galleries and scores each gallery with its corresponding `W_hj`. Thus I2T/T2I retrieval does not incorrectly apply one caption-view mapping to all caption views.
- Retrieval candidate counts are recorded, because C2/C3/C5 naturally have 2/3/5 captions per image in their galleries.

## 8. Geometry diagnostics

```bash
export TRAIN_MANIFEST_DIR=configs/attention_consensus/train_multiview
export OUTPUT_ROOT=outputs/ah_consensusalign_multiview
export SEED_INDICES="0 1 2 3 4"
bash src/ovss/attention_consensus/multiview/scripts/run_geometry.sh
```

Each `multiview_geometry.json` contains:

- 12 visual-view pairwise linear CKA and visual diversity (`1 - mean CKA`);
- K caption-view pairwise linear CKA and text diversity;
- visual/text native-factor cosine similarities;
- pairwise cosine similarity between all `12 x K` flattened native mapping matrices, plus same-head/different-caption and same-caption/different-head summaries.

Native mapping similarity compares the `W_hj` matrices, not their centering statistics; those remain mapping-specific and are preserved for inference.

## 9. OVSS inference with equal 60-map score fusion

Encode class prototypes with the repository's existing MPNet class encoder (same MPNet family used for caption embeddings):

```bash
python -m ovss.encode_text \
  --classes-file src/ovss/configs/voc20.json \
  --out outputs/ah_consensusalign_multiview/text/voc20_mpnet.pt \
  --device cuda:2
```

Run the fused E2-C5 model:

```bash
python -m ovss.attention_consensus.multiview.evaluate_ovss \
  --model outputs/ah_consensusalign_multiview/e2_c5/seed_0/model.pt \
  --text-features outputs/ah_consensusalign_multiview/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json \
  --data-root data --device cuda:2 --fusion-mode fused \
  --crop-batch-size 4 \
  --out outputs/ah_consensusalign_multiview/e2_c5/seed_0/voc20_fused.json
```

To run all four benchmarks for a model/seed, use this loop (change `MODEL` and `OUT_DIR` for E2, C2, C3 or C5):

```bash
export MODEL=outputs/ah_consensusalign_multiview/e2_c5/seed_0/model.pt
export OUT_DIR=outputs/ah_consensusalign_multiview/e2_c5/seed_0
export TEXT_ROOT=outputs/ah_consensusalign_multiview/text
for DATASET in voc20 context59 coco_stuff171 ade150; do
  case "$DATASET" in
    voc20) CONFIG=src/ovss/configs/voc20.json ;;
    context59) CONFIG=src/ovss/configs/context59.json ;;
    coco_stuff171) CONFIG=src/ovss/configs/coco_stuff171.json ;;
    ade150) CONFIG=src/ovss/configs/ade150.local.json ;;
  esac
  python -m ovss.encode_text --dataset-config "$CONFIG" \
    --out "$TEXT_ROOT/${DATASET}_mpnet.pt" --device cuda:2
  python -m ovss.attention_consensus.multiview.evaluate_ovss \
    --model "$MODEL" --text-features "$TEXT_ROOT/${DATASET}_mpnet.pt" \
    --dataset-config "$CONFIG" --data-root data --device cuda:2 \
    --fusion-mode fused --crop-batch-size 4 \
    --out "$OUT_DIR/${DATASET}_fused.json"
done
```

The evaluator reuses the original `OVSSPredictor.predict_image()` sliding-window geometry and `DINOv2Reg` raw patch extraction. The scorer computes each mapping's patch-to-text similarities with its own `mean_x`, `mean_y` and `weight`, then averages the 60 score maps. It never averages mapping matrices. The same evaluator also accepts the existing E2 baseline checkpoint with one mean-caption text view and applies the same equal-fusion rule over its 12 maps, giving a fair OVSS control for C2/C3/C5. This deliberately differs from the original E2 class-conditioned `beta` fusion; report that original readout separately if you also want to compare against it. Attention localization, attention cleaning and PAMR are disabled in this first comparison.

The implementation concatenates each head's native matrices only along the GEMM output dimension to batch their application. Each mapped feature is still normalized and scored independently before score-level averaging; this is algebraically equivalent to applying each `W_hj` separately.


For the clean E2 vs E2-C2/C3/C5 comparison, evaluate the E2 baseline with this same scorer (`fusion_mode=fused`) so it averages 12 maps uniformly, then evaluate C2/C3/C5 with 24/36/60 maps. The model checkpoint is still the original E2 checkpoint; only the score-fusion rule is held constant. Example:

```bash
python -m ovss.attention_consensus.multiview.evaluate_ovss \
  --model outputs/ah_consensusalign/e2_independent_heads/seed_0/model.pt \
  --text-features outputs/ah_consensusalign/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json --data-root data --device cuda:2 \
  --fusion-mode fused --out outputs/ah_consensusalign/e2_independent_heads/seed_0/voc20_fused.json
```

Then use the analogous command with each C2/C3/C5 model. Keep the original E2 `readout=dense` result as a separately labelled legacy baseline because its class-conditioned head weighting is a different fusion rule.

## 10. Fusion diagnostics and per-view segmentation performance

The same evaluator supports four modes:

- `fused`: mean of all `12 x K` mapping score maps;
- `head`: mean over all K caption mappings for one visual head;
- `caption`: mean over all 12 visual heads for one caption view;
- `mapping`: one individual `W_hj` score map.

Example individual map:

```bash
python -m ovss.attention_consensus.multiview.evaluate_ovss \
  --model outputs/ah_consensusalign_multiview/e2_c5/seed_0/model.pt \
  --text-features outputs/ah_consensusalign_multiview/text/voc20_mpnet.pt \
  --dataset-config src/ovss/configs/voc20.json --data-root data --device cuda:2 \
  --fusion-mode mapping --vision-view dinov2_b_head03 --text-view mpnet_caption04 \
  --max-images 50 --out outputs/ah_consensusalign_multiview/e2_c5/seed_0/diag_h03_c04.json
```

The optional full diagnostic sweep runs 12 head aggregates + 5 caption aggregates + 60 individual maps. It is expensive; use `MAX_IMAGES=50` for a first pass. Set `SAVE_SCORE_MAPS=1` if you also want to persist the score tensors for those runs:

```bash
export MODEL=outputs/ah_consensusalign_multiview/e2_c5/seed_0/model.pt
export TEXT_FEATURES=outputs/ah_consensusalign_multiview/text/voc20_mpnet.pt
export DATASET_CONFIG=src/ovss/configs/voc20.json
export OUT_DIR=outputs/ah_consensusalign_multiview/e2_c5/seed_0/view_diagnostics/voc20
export DATA_ROOT=data DEVICE=cuda:2 MAX_IMAGES=50
bash src/ovss/attention_consensus/multiview/scripts/run_diagnostic_sweep.sh
```

For a small number of images, `--save-score-maps <dir>` additionally stores the selected/fused `[classes,H,W]` score tensors. The per-view sweep JSONs report segmentation metrics for each head, caption view and native mapping separately.

## 11. E2 vs E2-C2/C3/C5 comparison

Keep the E2 baseline in its existing output directory and store the multi-view runs in `outputs/ah_consensusalign_multiview`. The summarizer accepts separate roots, so you do not need to move or copy the E2 results.

Use the existing E2 baseline root and the new multi-view root directly:

```bash
python -m ovss.attention_consensus.multiview.summarize_comparison \
  --baseline-root outputs/ah_consensusalign \
  --output-root outputs/ah_consensusalign_multiview \
  --seeds 0,1,2,3,4 \
  --datasets voc20,context59,coco_stuff171,ade150 \
  --out-csv outputs/ah_consensusalign_multiview/comparison.csv
```

For E2, the summarizer accepts the existing `alignment.json` and `{dataset}_dense.json` naming; for C2/C3/C5 it reads `alignment_multiview.json` and `{dataset}_fused.json`. It writes CSV and JSON with mean, standard deviation and number of available seeds. Missing results are left blank rather than invented.

## 12. Tests and smoke checks

Run from the repository root after installation:

```bash
pytest -q src/ovss/attention_consensus/multiview/tests
python -m compileall -q src/ovss/attention_consensus/multiview
```

The tests check deterministic per-image caption permutation, absence of caption averaging, score-level fusion equivalence to the arithmetic mean of native-map similarities, and head/caption/mapping diagnostic selection.

## 13. Scientific interpretation and cautions

1. E2-C2/C3/C5 test whether retaining multiple caption embeddings as distinct text views helps the shared geometry; they do not create five separate language encoders. Every view is produced by the same frozen MPNet encoder.
2. E2-C2/C3/C5 use the same original caption set, the same deterministic caption permutation, same visual features, same row index, same unpaired split seed, same PCA dimension and WP settings. The intended independent variable is the number of retained text views.
3. E2-C5 produces 60 native interfaces from one bridge. It does not fit 60 WP problems.
4. The validation set is paired and is used only for alignment/retrieval measurement. Training still uses disjoint image-ID sets and `num_pairs=0`.
5. Dense transfer from attention-pooled training features to raw patch tokens remains a hypothesis inherited from E2. The code exposes fused and per-view evaluation so this assumption can be tested rather than silently treated as guaranteed.
6. This archive implements the experiment code and includes synthetic unit tests. It does not claim that full COCO training or VOC/Context59/COCO-Stuff/ADE evaluation has been run. Those runs require your server, cached features, datasets and Conda environment.
