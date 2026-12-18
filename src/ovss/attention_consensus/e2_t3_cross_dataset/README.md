# Step17 · E2-T3 Cross-Dataset Unpaired Alignment

## Scientific protocol

Change only the visual corpus in a matched-budget comparison. All arms use the **same frozen COCO-B text tensors in the same order**. A and B are disjoint eligible COCO train2014 samples, each of size 20,000. ADE uses 20,000 official training RGB images, out of 20,210. ADE annotations are never opened in preparation/training. Every arm uses 12 visual heads and three text encoders, no anchors, and 36 native mappings.

| Arm | Vision | Language | Source-image set overlap | Supplied true pairs |
|---|---|---|---:|---:|
| `disjoint` | COCO-A | COCO-B | 0 | 0 |
| `full` | COCO-B (independently shuffled) | COCO-B | 20,000 | 0 |
| `cross_dataset` | ADE20K train | COCO-B | 0 (exact RGB audit) | 0 |

`full` is a **matched 20K shared-corpus control**, not a rerun of Step16's entire 82,783-image corpus. Full shares the source set, not a paired loss. The original E2-T3 paired-storage trainer splits a single index in half; it cannot be used for cross-corpus data. This adapter uses the upstream `layout=unpaired`, `fitting_data(...,num_pairs=0)`, and `ConsensusAlign.fit(...,anchors=None)` unchanged. All 20K rows on both sides reach fitting. Intra-modality row order is preserved. The unpaired manifest has separate indices and never masquerades as a paired manifest. The fixed data seed (default 123, separate from original `seed_at(0..4)`) freezes the same cohort across all optimizer seeds. If sampling variability is of interest, repeat the entire three-arm experiment with another `DATA_SEED`, report separately, and do not select the best cohort retrospectively.

## Repository audit and reuse

Audited via GitHub connector `Ocean-kang/MultiViewSeg`, `main`, reported HEAD `e9a4a1379c59791f00cedd4cb4069482c7b2bc82`. Read `src/consensusalign/{data,core}.py`, WP implementation, E2-T3 `run.sh`, `build_manifest.py`, encoders, original DINO/COCO extraction, original training/paired evaluator, E2-T3 dense evaluator and summarizer, benchmark configs. Step16's `e2_t3_full/` was not in the retrieved main tree; it is not an install dependency. The new training adapter calls the native unpaired loader and original core directly, because the existing training entry point hard-codes one-index identity and disjoint half-splitting. No existing file is replaced. No GitHub write was performed.

Confirmed original E2-T3 defaults: DINOv2 ViT-B/14-Reg, 448px, 12 CLS-to-patch attention weighted sums of final patch features; MPNet (`all-mpnet-base-v2`), CLIP-L/14 projected text (`openai/clip-vit-large-patch14`), DistilRoBERTa (`all-distilroberta-v1`), each 768 dimensions and five captions per group. Original loader normalizes caption rows, averages five, normalizes again. PCA latent dimension 768, uniform weighting, WP 30 clusters/30 restarts, batch 10,000, 100 iterations, four workers and four threads. ADE extractor is called with DINO model/hub/resolution read from the original cache metadata. Native maps and dense evaluation are unchanged. No PAMR, no new prompts, no background-threshold tuning.

## 1. Install

Upload `step17_e2_t3_cross_dataset.zip` to `~/code/oymk/` and run:

```bash
cd ~/code/oymk/ConsensusAlign
unzip -n ../step17_e2_t3_cross_dataset.zip -d .
conda activate /home/master/software/oymk/consensusalign
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export STEP17=src/ovss/attention_consensus/e2_t3_cross_dataset/run.sh
python -m unittest discover -s src/ovss/attention_consensus/e2_t3_cross_dataset/tests -v
```

`-n` avoids overwriting an existing experiment. Archive is rooted at `src/` and contains only the new directory. Existing E2-T3 dependencies (torch, Pillow, torchvision, tqdm, transformers, original WP dependencies) are sufficient. No pip install is required if E2-T3 works. No GPU is required for `plan`, `materialize`, or original CPU fitting. CUDA is used for DINO feature extraction and the original OVSS inference. Original full SVD and WP can use significant CPU RAM; keep one fit process at a time initially. Allow disk for the original caches plus roughly a few GB for new tensors/shards and checkpoints (depends on stored precision and seed count).

## 2. Data requirements and environment

Existing source train/val E2-T3 manifests must reference full COCO train2014 and paired official COCO val2014 feature caches, each with the original tensor sidecars and authoritative indices. Val may be an existing verified subset of official val2014. The original train manifest must cover all official train groups. If a manifest is absent but the corresponding original head and caption caches exist, run the original E2-T3 `prepare` stage first, using the correct `BASE`, `TEXT_ROOT` and `MANIFEST_ROOT`. Do not replace working caches. Original raw COCO train2014/val2014 RGB and annotation JSON are required **for duplicate/official membership audit**, even though the cross-dataset fit does not consume any COCO RGB features. The seven benchmark validation image trees and configs must be accessible for exact duplicate screening; masks are needed only by the original OVSS evaluator.

Inspect paths (follow symlinks only if needed):

```bash
find -L data -name captions_train2014.json -o -name captions_val2014.json
find -L data -type d \( -name train2014 -o -name val2014 -o -name ADEChallengeData2016 \)
ls configs/attention_consensus_e2_t3/{train,val}/e2_t3.json
```

Set the **actual** COCO paths on the server; the following are examples, not assumed to exist:

```bash
export COCO_TRAIN_JSON=data/mscoco14/annotations/captions_train2014.json
export COCO_VAL_JSON=data/mscoco14/annotations/captions_val2014.json
export COCO_TRAIN_IMAGES=data/mscoco14/train2014
export COCO_VAL_IMAGES=data/mscoco14/val2014
export DATA_ROOT=data
export ADE_TRAIN="$DATA_ROOT/ade/ADEChallengeData2016/images/training"
export ADE_VAL="$DATA_ROOT/ade/ADEChallengeData2016/images/validation"
export TRAIN_MANIFEST=configs/attention_consensus_e2_t3/train/e2_t3.json
export VAL_MANIFEST=configs/attention_consensus_e2_t3/val/e2_t3.json
export CUDA_VISIBLE_DEVICES=0
export DEVICE=cuda:0
export SAMPLES=20000 DATA_SEED=123 SEED_INDICES=0 PAMR=0
```

Both ADE roots must be official sibling `training`/`validation` folders, counts 20,210 and 2,000. ADE150 config must reference exactly that held-out validation tree. The original seven E2-T3 benchmark configs are used; fix missing local dataset symlinks as needed rather than editing evaluation logic.

## 3. Data audit and feature preparation

```bash
bash "$STEP17" plan         # official splits, cache identities, duplicate filtering, fixed sample plan
bash "$STEP17" extract      # original DINO extraction, only 20K selected ADE images
bash "$STEP17" materialize  # reuse/slice COCO caches; write all 3 native unpaired manifests
bash "$STEP17" check        # validate manifests and cache integrity
```

Or `bash "$STEP17" prepare` combines the first three stages and resumes a valid existing plan. Immutable plan path is `data/ovss/attention_consensus_e2_t3_cross_dataset/n20000_data123/plan.json`. New `WORK` directory is necessary for a different data cohort. If an original source manifest or cache changed, the audit refuses to silently reuse it. `extract` uses the original resumable DINO shard cache. If a derived tensor/sidecar is incomplete, move the specific incomplete pair aside and rerun materialize; do not remove the original E2 caches. Audit fails rather than silently dropping below 20K eligible rows (ADE has only 210 spare images). Do not try many seeds to cherry-pick a successful cohort; investigate the reported reason.

The duplicate screen uses exact SHA256 of decoded RGB pixels (including dimensions); metadata-only re-encoding without pixel changes is caught. It checks selected images across COCO-A, COCO-B, ADE and all held-out image corpora; B caption groups are also screened against repeated normalized held-out groups and within B. Official split IDs and kept caption IDs must not intersect. Sampling is random without replacement **conditional on these exclusion criteria**; B is chosen first, then A and ADE are screened against B and existing eligible visual pools. Evaluation images are used only to reject exact duplicates, never to optimize maps or tune parameters. No masks/classes are read during selection. Exact RGB equality cannot detect all resized/cropped/recompressed near duplicates; pretrained encoder training-data overlap is outside this audit. Raw COCO cache image-to-feature equivalence is trusted from existing extraction provenance rather than re-encoding all COCO images. Cache source/derived tensor SHA256, ordered IDs, caption IDs, metadata, evaluation config and file inventory are recorded. Re-run a new audit if image data change; inventory checks use paths/size/mtime, not full image decoding every evaluation.

## 4. Fit and evaluate one seed

```bash
export ARMS='disjoint cross_dataset'
export SEED_INDICES='0'
bash "$STEP17" train
bash "$STEP17" alignment
export BENCHMARKS='voc20 voc21 context59 context60 ade150 coco_stuff171 cityscapes'
bash "$STEP17" classes
# Optional inference smoke only (does not enter summary):
BENCHMARKS='voc20 ade150' MAX_IMAGES=5 bash "$STEP17" ovss
MAX_IMAGES=0 bash "$STEP17" ovss
bash "$STEP17" summary
```

`alignment` can only consume the audited paired COCO val manifest. It does not evaluate training row identity. Reports mean rank, FOSCTTM (caption-group mean), and bidirectional R@1/5/10 with all five captions. It uses the original evaluator's block-size and native-map metrics. Run time depends heavily on held-out set size. `classes` delegates to original E2-T3 and encodes a shared cache once. `ovss` uses original E2-T3 dense predictor, class prompts, background treatment, resizing, sliding windows and fusion. Seven datasets, PAMR disabled by default and enforced for this primary comparison. `MAX_IMAGES>0` is smoke-only; no smoke output is included in final summary. Existing complete compatible training runs are verified and skipped; a partial/incompatible training run must be moved aside explicitly. Evaluations recompute rather than silently accepting a prior JSON. The output root includes the data cohort.

Add matched full control:

```bash
export ARMS='full'
bash "$STEP17" train
bash "$STEP17" alignment
bash "$STEP17" ovss
bash "$STEP17" summary
```

Five-seed experiment:

```bash
export ARMS='disjoint full cross_dataset'
export SEED_INDICES='0 1 2 3 4'
bash "$STEP17" train
bash "$STEP17" alignment
MAX_IMAGES=0 bash "$STEP17" ovss
bash "$STEP17" summary
```

Do not change hyperparameters between arms. Default `WP_BATCH_SIZE=10000`, `WP_ITERATIONS=100`, `WP_CLUSTERS=30`, `WP_RESTARTS=30`, `LATENT_DIM=768`, `WP_WORKERS=4`, `WP_THREADS=4`. Smaller smoke fit, if desired, uses a **separate** cohort/output root (`SAMPLES=1024`, `WP_BATCH_SIZE=512`, `LATENT_DIM=64`, `WP_CLUSTERS=10`, `WP_RESTARTS=1`, `WP_ITERATIONS=1`); never compare smoke against primary 20K results. The upstream PCA/WP is CPU-based; `DEVICE` is for extraction/evaluation, not WP fit.

## 5. Outputs and interpretation

```text
data/ovss/attention_consensus_e2_t3_cross_dataset/n20000_data123/
  plan.json / data_audit.json
  indices/{coco_a,coco_b,ade,text_b}.json
  features/{coco_a,coco_b,ade,text_b}/
  manifests/{disjoint,full,cross_dataset}.json
outputs/ah_consensusalign_multiview/e2_t3_cross_dataset/n20000_data123/
  logs/
  shared/text/<dataset>/
  <arm>/seed_0/{model.pt,run.json,config.json,history.json,alignment.json}
  <arm>/seed_0/native_mappings/        # 36 mappings and index
  <arm>/seed_0/<dataset>_dense.json
  <arm>/seed_0/eval_provenance/         # model/result SHA binding
  <arm>/summary.json                   # original E2-T3 aggregate
  comparison.json / comparison.csv / global_dense_per_seed.csv
```

`comparison.json`: mean, sample standard deviation (null with one seed), n, per-seed values and paired-seed deltas vs disjoint, in mIoU percentage points. Alignment metrics are arithmetic mean over 36 native-map metrics, not fused retrieval. Missing results remain missing. `global_dense_per_seed.csv` supports H4 analysis. For sharing results, zip the output JSON/CSV/logs plus `data_audit.json` and `plan.json`; model and native tensors are optional. No dataset or cache is included in this delivery.

H1: performance above a meaningful baseline supports shared geometry, but this experiment by itself does not establish a theoretical identity. H2: effective OVSS without instance-pair supervision supports non-necessity under the given pretrained encoders; do not claim these encoders were trained without paired data. H3: ADE150 improvement could be unlabeled target-domain adaptation. Examine C59/COCO-Stuff/Cityscapes/VOC separately to evaluate cross-domain generalization. H4: inspect paired held-out image metrics and OVSS jointly; disagreement is informative, but five seeds do not establish statistical independence. None of the hypotheses are treated as proven before results.

## Validation status

See `VERIFICATION.txt`. Local static compilation, shell syntax and pure protocol tests have been run. The actual training and GPU pipeline require the user's checkout, data and caches; they were not executed here. No scientific metrics are fabricated.
