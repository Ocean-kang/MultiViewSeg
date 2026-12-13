#!/usr/bin/env bash
# Optional and expensive: evaluates 12 head means, K caption means, and 12*K individual maps.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${MODEL:?Set MODEL to an E2-C5 model.pt}"
: "${TEXT_FEATURES:?Set TEXT_FEATURES}"
: "${DATASET_CONFIG:?Set DATASET_CONFIG}"
: "${OUT_DIR:?Set OUT_DIR}"
DATA_ROOT="${DATA_ROOT:-data}"
DEVICE="${DEVICE:-cuda:0}"
CROP_BATCH_SIZE="${CROP_BATCH_SIZE:-4}"
MAX_IMAGES="${MAX_IMAGES:-50}"
mkdir -p "$OUT_DIR"
EXTRA=()
if [[ "$MAX_IMAGES" != "0" ]]; then EXTRA+=(--max-images "$MAX_IMAGES"); fi
SAVE_SCORE_MAPS="${SAVE_SCORE_MAPS:-0}"

for h in $(seq -w 0 11); do
  NAME="dinov2_b_head${h}"
  MAP_EXTRA=()
  if [[ "$SAVE_SCORE_MAPS" == "1" ]]; then MAP_EXTRA+=(--save-score-maps "$OUT_DIR/score_maps/head_${h}"); fi
  python -m ovss.attention_consensus.multiview.evaluate_ovss \
    --model "$MODEL" --text-features "$TEXT_FEATURES" --dataset-config "$DATASET_CONFIG" \
    --data-root "$DATA_ROOT" --device "$DEVICE" --fusion-mode head --vision-view "$NAME" \
    --crop-batch-size "$CROP_BATCH_SIZE" --out "$OUT_DIR/head_${h}.json" "${EXTRA[@]}" "${MAP_EXTRA[@]}"
done
for j in 00 01 02 03 04; do
  NAME="mpnet_caption${j}"
  MAP_EXTRA=()
  if [[ "$SAVE_SCORE_MAPS" == "1" ]]; then MAP_EXTRA+=(--save-score-maps "$OUT_DIR/score_maps/caption_${j}"); fi
  python -m ovss.attention_consensus.multiview.evaluate_ovss \
    --model "$MODEL" --text-features "$TEXT_FEATURES" --dataset-config "$DATASET_CONFIG" \
    --data-root "$DATA_ROOT" --device "$DEVICE" --fusion-mode caption --text-view "$NAME" \
    --crop-batch-size "$CROP_BATCH_SIZE" --out "$OUT_DIR/caption_${j}.json" "${EXTRA[@]}" "${MAP_EXTRA[@]}"
done
for h in $(seq -w 0 11); do
  for j in 00 01 02 03 04; do
    MAP_EXTRA=()
    if [[ "$SAVE_SCORE_MAPS" == "1" ]]; then MAP_EXTRA+=(--save-score-maps "$OUT_DIR/score_maps/map_h${h}_c${j}"); fi
    python -m ovss.attention_consensus.multiview.evaluate_ovss \
      --model "$MODEL" --text-features "$TEXT_FEATURES" --dataset-config "$DATASET_CONFIG" \
      --data-root "$DATA_ROOT" --device "$DEVICE" --fusion-mode mapping \
      --vision-view "dinov2_b_head${h}" --text-view "mpnet_caption${j}" \
      --crop-batch-size "$CROP_BATCH_SIZE" --out "$OUT_DIR/map_h${h}_c${j}.json" "${EXTRA[@]}" "${MAP_EXTRA[@]}"
  done
done
