#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${TRAIN_MANIFEST_DIR:?Set TRAIN_MANIFEST_DIR}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
SEED_INDICES="${SEED_INDICES:-0 1 2 3 4}"
MAX_ROWS="${MAX_ROWS:-8000}"
for EXP in e2_c2 e2_c3 e2_c5; do
  for SEED_INDEX in $SEED_INDICES; do
    python -m ovss.attention_consensus.multiview.analyze_geometry \
      --model "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/model.pt" \
      --manifest "$TRAIN_MANIFEST_DIR/$EXP.json" \
      --max-rows "$MAX_ROWS" \
      --out "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/multiview_geometry.json"
  done
done
