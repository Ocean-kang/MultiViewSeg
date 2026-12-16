#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py ]] || { echo 'Run from repository root'; exit 1; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M=ovss.attention_consensus
T=$M.e2_v2_t3
STAGE=${1:-}
BASE=${BASE:-data/ovss/attention_consensus}
BASE_MANIFEST_ROOT=${BASE_MANIFEST_ROOT:-configs/attention_consensus_e2_t3}
BASE_OUT_ROOT=${BASE_OUT_ROOT:-outputs/ah_consensusalign_multiview/e2_t3}
CLASS_ROOT=${CLASS_ROOT:-$BASE_OUT_ROOT/text}
VISUAL_ROOT=${VISUAL_ROOT:-data/ovss/attention_consensus_e2_v2_t3}
MANIFEST_ROOT=${MANIFEST_ROOT:-configs/attention_consensus_e2_v2_t3}
OUT_ROOT=${OUT_ROOT:-outputs/ah_consensusalign_multiview/e2_v2_t3}
DEVICE=${DEVICE:-cuda:0}
BATCH_IMAGES=${BATCH_IMAGES:-8}
WORKERS=${WORKERS:-4}
SEED_INDICES=${SEED_INDICES:-0}
SPLITS=${SPLITS:-'train val'}
TRAIN_ARMS=${TRAIN_ARMS:-joint}
MODES=${MODES:-joint}
BENCHMARKS=${BENCHMARKS:-'voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60'}
PAMR=${PAMR:-0}
BG_THRESHOLD=${BG_THRESHOLD:-}
SKIP_EXISTING=${SKIP_EXISTING:-0}
DATA_ROOT=${DATA_ROOT:-data}
MAX_IMAGES=${MAX_IMAGES:-0}
CROP_BATCH_SIZE=${CROP_BATCH_SIZE:-4}
[[ "$PAMR" == 0 || "$PAMR" == 1 ]] || { echo 'PAMR must be 0 or 1'; exit 2; }
mkdir -p "$OUT_ROOT/logs"
run() { local tag=$1; shift; "$@" 2>&1 | tee "$OUT_ROOT/logs/$tag.log"; }
case "$STAGE" in
check)
  run check python -m "$T.dinov3_backend" --device "$DEVICE"
  ;;
extract)
  for split in $SPLITS; do
    case "$split" in
      train) image_root=${COCO_TRAIN_ROOT:?Set COCO_TRAIN_ROOT to the COCO train2014 image directory} ;;
      val) image_root=${COCO_VAL_ROOT:?Set COCO_VAL_ROOT to the COCO val2014 image directory} ;;
      *) echo "Unknown split $split"; exit 1 ;;
    esac
    run "extract_$split" python -m "$T.extract_dinov3_attention" --image-index "$BASE/$split/${split}_index.json" --image-root "$image_root" --out-dir "$VISUAL_ROOT/$split/dinov3" --device "$DEVICE" --batch-size "$BATCH_IMAGES" --workers "$WORKERS"
  done
  ;;
prepare)
  for split in $SPLITS; do
    run "prepare_$split" python -m "$T.build_manifest" --base-manifest "$BASE_MANIFEST_ROOT/$split/e2_t3.json" --heads-dir "$VISUAL_ROOT/$split/dinov3" --out-dir "$MANIFEST_ROOT/$split"
  done
  ;;
train|alignment)
  for arm in $TRAIN_ARMS; do
    [[ "$arm" == joint || "$arm" == v3 ]] || { echo "Unknown arm: $arm"; exit 1; }
    for seed in $SEED_INDICES; do
      d="$OUT_ROOT/$arm/seed_$seed"
      if [[ "$STAGE" == train ]]; then
        if [[ -f "$d/model.pt" && -f "$d/run.json" && -f "$d/native_mappings/index.json" ]]; then echo "Complete run: $d; skipping (use fresh OUT_ROOT for changed settings)"; continue; fi
        run "train_${arm}_$seed" python -m "$M.training.train_consensus" --manifest "$MANIFEST_ROOT/train/$arm.json" --output "$d/model.pt" --seed-index "$seed" --latent-dim 768 --weighting uniform --clusters 30 --restarts 30 --batch-size 10000 --iterations 100 --workers "${WP_WORKERS:-4}" --threads "${WP_THREADS:-4}"
      else
        run "alignment_${arm}_$seed" python -m "$T.evaluate_alignment" --model "$d/model.pt" --manifest "$MANIFEST_ROOT/val/$arm.json" --out "$d/alignment.json" --block-size "${BLOCK_SIZE:-256}"
      fi
    done
  done
  ;;
classes|ovss)
  for ds in $BENCHMARKS; do
    case "$ds" in
      voc20|voc21) cfg="src/ovss/configs/$ds.json" ;;
      context59|coco_stuff171|ade150|cityscapes|context60) cfg="src/ovss/configs/$ds.local.json" ;;
      *) echo "Unknown dataset: $ds"; exit 1 ;;
    esac
    if [[ "$STAGE" == classes ]]; then
      # Existing class caches are read-only; generate only in an empty destination.
      complete=1
      for name in mpnet clip_vitl14 distilroberta; do
        [[ -f "$CLASS_ROOT/$ds/$name.pt" && -f "$CLASS_ROOT/$ds/$name.pt.meta.json" ]] || complete=0
      done
      if [[ "$complete" == 1 ]]; then echo "Reusing existing class features: $CLASS_ROOT/$ds"; continue; fi
      if [[ -d "$CLASS_ROOT/$ds" ]] && [[ -n "$(ls -A "$CLASS_ROOT/$ds")" ]]; then echo "Incomplete class cache; choose a new CLASS_ROOT: $CLASS_ROOT/$ds"; exit 1; fi
      run "classes_$ds" python -m "$M.e2_t3.encode_classes" --dataset-config "$cfg" --out-dir "$CLASS_ROOT/$ds" --device "$DEVICE"
      continue
    fi
    for mode in $MODES; do
      case "$mode" in
        joint|joint_v2|joint_v3) arm=joint ;;
        v3|ensemble) arm=v3 ;;
        *) echo "Unknown mode: $mode"; exit 1 ;;
      esac
      for seed in $SEED_INDICES; do
        d="$OUT_ROOT/$arm/seed_$seed"
        extra=(); suffix=dense
        [[ "$PAMR" == 0 ]] || suffix="${suffix}_pamr"
        if [[ -n "$BG_THRESHOLD" && ( "$ds" == voc21 || "$ds" == context60 ) ]]; then
          [[ "$BG_THRESHOLD" =~ ^-?[0-9]+([.][0-9]+)?$ ]] || { echo 'Invalid BG_THRESHOLD'; exit 2; }
          extra+=(--background-threshold "$BG_THRESHOLD"); suffix="${suffix}_bgthr_${BG_THRESHOLD}"
        fi
        if [[ "$MAX_IMAGES" != 0 ]]; then suffix="${suffix}_smoke_${MAX_IMAGES}"; fi
        if [[ "$mode" == ensemble ]]; then extra+=(--v2-model "$BASE_OUT_ROOT/seed_$seed/model.pt"); fi
        target="$OUT_ROOT/eval/$mode/seed_$seed/${ds}_$suffix.json"
        if [[ "$SKIP_EXISTING" == 1 && -s "$target" ]]; then echo "Existing: $target"; continue; fi
        run "ovss_${mode}_${ds}_${seed}_$suffix" python -m "$T.evaluate_ovss" --model "$d/model.pt" --text-dir "$CLASS_ROOT/$ds" --dataset-config "$cfg" --data-root "$DATA_ROOT" --device "$DEVICE" --crop-batch-size "$CROP_BATCH_SIZE" --max-images "$MAX_IMAGES" --pamr "$PAMR" --mode "$mode" "${extra[@]}" --out "$target"
      done
    done
  done
  ;;
summary)
  python -m "$T.summarize" --output-root "$OUT_ROOT" --baseline-root "$BASE_OUT_ROOT" --seeds $SEED_INDICES
  ;;
*) echo 'Usage: run.sh {check|extract|prepare|train|alignment|classes|ovss|summary}'; exit 2 ;;
esac
