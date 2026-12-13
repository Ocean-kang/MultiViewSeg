#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${IMAGE_INDEX:?Set IMAGE_INDEX, e.g. data/ovss/attention_consensus/train/train_index.json}"
: "${FEATURES_DIR:?Set FEATURES_DIR containing mpnet_captions.pt and head00.pt..head11.pt}"
CONFIG="${CONFIG:-src/ovss/attention_consensus/multiview/configs/default.json}"
CAPTION_ORDER_SEED="${CAPTION_ORDER_SEED:-}"
EXTRA=(--config "$CONFIG")
if [[ -n "$CAPTION_ORDER_SEED" ]]; then EXTRA+=(--seed "$CAPTION_ORDER_SEED"); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA+=(--overwrite); fi
python -m ovss.attention_consensus.multiview.prepare_caption_views \
  --image-index "$IMAGE_INDEX" \
  --caption-features "$FEATURES_DIR/mpnet_captions.pt" \
  --out-dir "$FEATURES_DIR" \
  "${EXTRA[@]}"
