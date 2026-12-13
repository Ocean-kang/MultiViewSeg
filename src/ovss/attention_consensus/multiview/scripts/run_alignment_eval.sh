#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${VAL_MANIFEST_DIR:?Set VAL_MANIFEST_DIR containing e2_c2.json/e2_c3.json/e2_c5.json}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT used by training}"
SEED_INDICES="${SEED_INDICES:-0 1 2 3 4}"
BLOCK_SIZE="${BLOCK_SIZE:-256}"
for EXP in e2_c2 e2_c3 e2_c5; do
  for SEED_INDEX in $SEED_INDICES; do
    python -m ovss.attention_consensus.multiview.evaluate_alignment \
      --model "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/model.pt" \
      --manifest "$VAL_MANIFEST_DIR/$EXP.json" \
      --block-size "$BLOCK_SIZE" \
      --out "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/alignment_multiview.json"
  done
done
