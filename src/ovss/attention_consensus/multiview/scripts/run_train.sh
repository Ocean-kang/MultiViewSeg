#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
: "${TRAIN_MANIFEST_DIR:?Set TRAIN_MANIFEST_DIR containing e2_c2.json/e2_c3.json/e2_c5.json}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
SEED_INDICES="${SEED_INDICES:-0 1 2 3 4}"
CONFIG="${CONFIG:-src/ovss/attention_consensus/multiview/configs/default.json}"
WEIGHTING="${WEIGHTING:-}"
LATENT_DIM="${LATENT_DIM:-}"
CLUSTERS="${CLUSTERS:-}"
RESTARTS="${RESTARTS:-}"
BATCH_SIZE="${WP_BATCH_SIZE:-}"
ITERATIONS="${WP_ITERATIONS:-}"
WORKERS="${WP_WORKERS:-}"
THREADS="${WP_THREADS:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
EXTRA=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA+=(--overwrite); fi

for EXP in e2_c2 e2_c3 e2_c5; do
  for SEED_INDEX in $SEED_INDICES; do
    OUT="$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/model.pt"
    if [[ -f "$OUT" && "$SKIP_EXISTING" == "1" && "${OVERWRITE:-0}" != "1" ]]; then
      echo "[skip] $OUT already exists"
      continue
    fi
    python -m ovss.attention_consensus.multiview.validate_unpaired \
      --manifest "$TRAIN_MANIFEST_DIR/$EXP.json" \
      --seed-index "$SEED_INDEX" \
      --out "$OUTPUT_ROOT/$EXP/seed_${SEED_INDEX}/unpaired_validation.json"
    CMD=(python -m ovss.attention_consensus.multiview.train_from_config
      --config "$CONFIG"
      --manifest "$TRAIN_MANIFEST_DIR/$EXP.json"
      --output "$OUT"
      --seed-index "$SEED_INDEX")
    [[ -n "$LATENT_DIM" ]] && CMD+=(--latent-dim "$LATENT_DIM")
    [[ -n "$WEIGHTING" ]] && CMD+=(--weighting "$WEIGHTING")
    [[ -n "$CLUSTERS" ]] && CMD+=(--clusters "$CLUSTERS")
    [[ -n "$RESTARTS" ]] && CMD+=(--restarts "$RESTARTS")
    [[ -n "$BATCH_SIZE" ]] && CMD+=(--batch-size "$BATCH_SIZE")
    [[ -n "$ITERATIONS" ]] && CMD+=(--iterations "$ITERATIONS")
    [[ -n "$WORKERS" ]] && CMD+=(--workers "$WORKERS")
    [[ -n "$THREADS" ]] && CMD+=(--threads "$THREADS")
    CMD+=("${EXTRA[@]}")
    "${CMD[@]}"
  done
done
