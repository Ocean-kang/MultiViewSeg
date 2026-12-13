#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${TRAIN_INDEX:?Set TRAIN_INDEX}"
: "${TRAIN_FEATURES_DIR:?Set TRAIN_FEATURES_DIR}"
: "${TRAIN_MANIFEST_DIR:?Set TRAIN_MANIFEST_DIR}"
: "${VAL_INDEX:?Set VAL_INDEX}"
: "${VAL_FEATURES_DIR:?Set VAL_FEATURES_DIR}"
: "${VAL_MANIFEST_DIR:?Set VAL_MANIFEST_DIR}"
CONFIG="${CONFIG:-src/ovss/attention_consensus/multiview/configs/default.json}"
COUNTS="${COUNTS:-}"
EXTRA=(--config "$CONFIG")
if [[ -n "$COUNTS" ]]; then EXTRA+=(--counts "$COUNTS"); fi
python -m ovss.attention_consensus.multiview.build_manifests \
  --image-index "$TRAIN_INDEX" --features-dir "$TRAIN_FEATURES_DIR" \
  --out-dir "$TRAIN_MANIFEST_DIR" "${EXTRA[@]}"
python -m ovss.attention_consensus.multiview.build_manifests \
  --image-index "$VAL_INDEX" --features-dir "$VAL_FEATURES_DIR" \
  --out-dir "$VAL_MANIFEST_DIR" "${EXTRA[@]}"
