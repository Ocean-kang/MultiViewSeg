#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${MODEL:?Set MODEL to an E2-C2/C3/C5 model.pt}"
: "${TEXT_FEATURES:?Set TEXT_FEATURES to an MPNet class-prototype tensor}"
: "${DATASET_CONFIG:?Set DATASET_CONFIG, e.g. src/ovss/configs/voc20.json}"
: "${OUT:?Set OUT}"
DATA_ROOT="${DATA_ROOT:-data}"
DEVICE="${DEVICE:-cuda:0}"
CROP_BATCH_SIZE="${CROP_BATCH_SIZE:-4}"
MAX_IMAGES="${MAX_IMAGES:-0}"
EXTRA=()
if [[ "$MAX_IMAGES" != "0" ]]; then EXTRA+=(--max-images "$MAX_IMAGES"); fi
python -m ovss.attention_consensus.multiview.evaluate_ovss \
  --model "$MODEL" --text-features "$TEXT_FEATURES" \
  --dataset-config "$DATASET_CONFIG" --data-root "$DATA_ROOT" \
  --device "$DEVICE" --fusion-mode fused \
  --crop-batch-size "$CROP_BATCH_SIZE" --out "$OUT" \
  "${EXTRA[@]}"
