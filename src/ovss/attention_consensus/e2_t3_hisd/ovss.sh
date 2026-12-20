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
        run "ovss_${ds}_${seed}_$suffix" python -m "$M.e2_t3_hisd.evaluate_ovss" --model "$d/model.pt" --text-dir "$OUT_ROOT/text/$ds" --dataset-config "$cfg" --data-root "$DATA_ROOT" --device "$DEVICE" --crop-batch-size "$CROP_BATCH_SIZE" --max-images "$MAX_IMAGES" --pamr "$PAMR" "${extra[@]}" --out "$target"

      done
    fi
  done
  ;;
esac
