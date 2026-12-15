#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. All new artifacts use independent paths.
[[ -f src/consensusalign/core.py ]] || { echo 'Run from ConsensusAlign repository root'; exit 1; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M=ovss.attention_consensus
T=$M.e2_t3
STAGE=${1:-}
BASE=${BASE:-data/ovss/attention_consensus}
TEXT_ROOT=${TEXT_ROOT:-data/ovss/attention_consensus_e2_t3}
MANIFEST_ROOT=${MANIFEST_ROOT:-configs/attention_consensus_e2_t3}
OUT_ROOT=${OUT_ROOT:-outputs/ah_consensusalign_multiview/e2_t3}
DEVICE=${DEVICE:-cuda:0}
BATCH_IMAGES=${BATCH_IMAGES:-16}
SEED_INDICES=${SEED_INDICES:-0}
SPLITS=${SPLITS:-'train val'}
BENCHMARKS=${BENCHMARKS:-'voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60'}
PAMR=${PAMR:-0}
BG_THRESHOLD=${BG_THRESHOLD:-}
SKIP_EXISTING=${SKIP_EXISTING:-0}
[[ "$PAMR" == 0 || "$PAMR" == 1 ]] || { echo 'PAMR must be 0 or 1'; exit 2; }
DATA_ROOT=${DATA_ROOT:-data}
MAX_IMAGES=${MAX_IMAGES:-0}
CROP_BATCH_SIZE=${CROP_BATCH_SIZE:-4}
mkdir -p "$OUT_ROOT/logs"
run() { local tag=$1; shift; "$@" 2>&1 | tee "$OUT_ROOT/logs/$tag.log"; }
case "$STAGE" in
prepare)
  for split in $SPLITS; do
    index="$BASE/$split/${split}_index.json"
    heads="$BASE/$split/features"
    text="$TEXT_ROOT/$split"
    [[ -f "$index" ]] || { echo "Missing index: $index"; exit 1; }
    for h in $(seq -w 0 11); do
      [[ -f "$heads/head$h.pt" && -f "$heads/head$h.pt.meta.json" ]] || { echo "Missing head cache: $heads/head$h.pt or sidecar"; exit 1; }
    done
    mkdir -p "$text"
    mpnet="$heads/mpnet_captions.pt"
    # Do not overwrite the E2 baseline cache. If absent, extract into new root.
    if [[ ! -f "$mpnet" ]]; then
      mpnet="$text/mpnet_captions.pt"
      run "${split}_mpnet" python -m "$M.extraction.extract_mpnet_captions" --image-index "$index" --out "$mpnet" --device "$DEVICE" --batch-images "$BATCH_IMAGES"
    fi
    run "${split}_clip" python -m "$T.extract_clip" --image-index "$index" --out "$text/clip_vitl14_captions.pt" --device "$DEVICE" --batch-images "$BATCH_IMAGES"
    run "${split}_roberta" python -m "$M.extraction.extract_mpnet_captions" --image-index "$index" --out "$text/distilroberta_captions.pt" --model-name sentence-transformers/all-distilroberta-v1 --device "$DEVICE" --batch-images "$BATCH_IMAGES" --max-length 128
    run "${split}_manifest" python -m "$T.build_manifest" --image-index "$index" --heads-dir "$heads" --mpnet "$mpnet" --clip "$text/clip_vitl14_captions.pt" --distilroberta "$text/distilroberta_captions.pt" --out "$MANIFEST_ROOT/$split/e2_t3.json"
  done
  ;;
train)
  for seed in $SEED_INDICES; do
    d="$OUT_ROOT/seed_$seed"
    if [[ -f "$d/model.pt" && -f "$d/run.json" && -f "$d/native_mappings/index.json" ]]; then echo "Existing complete run: $d; skipping"; continue; fi
    run "train_seed_$seed" python -m "$M.training.train_consensus" --manifest "$MANIFEST_ROOT/train/e2_t3.json" --output "$d/model.pt" --seed-index "$seed" --latent-dim 768 --weighting uniform --clusters 30 --restarts 30 --batch-size 10000 --iterations 100 --workers "${WP_WORKERS:-4}" --threads "${WP_THREADS:-4}"
  done
  ;;
alignment)
  for seed in $SEED_INDICES; do
    d="$OUT_ROOT/seed_$seed"
    run "alignment_seed_$seed" python -m "$M.training.evaluate_alignment" --model "$d/model.pt" --manifest "$MANIFEST_ROOT/val/e2_t3.json" --out "$d/alignment.json" --block-size "${BLOCK_SIZE:-256}"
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
      run "classes_$ds" python -m "$T.encode_classes" --dataset-config "$cfg" --out-dir "$OUT_ROOT/text/$ds" --device "$DEVICE"
    else
      for seed in $SEED_INDICES; do
        d="$OUT_ROOT/seed_$seed"
        suffix=dense
        [[ "$PAMR" == 0 ]] || suffix="${suffix}_pamr"
        extra=()
        if [[ -n "$BG_THRESHOLD" && ( "$ds" == voc21 || "$ds" == context60 ) ]]; then
          [[ "$BG_THRESHOLD" =~ ^-?[0-9]+([.][0-9]+)?$ ]] || { echo 'Invalid BG_THRESHOLD'; exit 2; }
          extra=(--background-threshold "$BG_THRESHOLD")
          suffix="${suffix}_bgthr_${BG_THRESHOLD}"
        fi
        if [[ "$MAX_IMAGES" != 0 ]]; then suffix="${suffix}_smoke_${MAX_IMAGES}"; fi
        target="$d/${ds}_$suffix.json"
        if [[ "$SKIP_EXISTING" == 1 && -s "$target" ]]; then echo "Existing: $target"; continue; fi
        run "ovss_${ds}_${seed}_$suffix" python -m "$T.evaluate_ovss" --model "$d/model.pt" --text-dir "$OUT_ROOT/text/$ds" --dataset-config "$cfg" --data-root "$DATA_ROOT" --device "$DEVICE" --crop-batch-size "$CROP_BATCH_SIZE" --max-images "$MAX_IMAGES" --pamr "$PAMR" "${extra[@]}" --out "$target"

      done
    fi
  done
  ;;
summary)
  # shellcheck disable=SC2086
  python -m "$T.summarize" --output-root "$OUT_ROOT" --seeds $SEED_INDICES
  ;;
*) echo 'Usage: run.sh {prepare|train|alignment|classes|ovss|summary}'; exit 2 ;;
esac
