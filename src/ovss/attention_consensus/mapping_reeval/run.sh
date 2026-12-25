#!/usr/bin/env bash
set -euo pipefail
[[ -f src/ovss/attention_consensus/e2_t3_fast/ovss.py ]] || {
  echo "Run from ConsensusAlign root with Step23 installed." >&2; exit 1; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
M=ovss.attention_consensus.mapping_reeval
if [[ ${1:-} == test ]]; then exec python -B -m "$M.selftest" -v; fi
if [[ -z ${DINOV3_REPO:-} && -f ../dinov3/dinov3/hub/backbones.py ]]; then
  export DINOV3_REPO="$PWD/../dinov3"
fi
if [[ -z ${DINOV3_WEIGHTS:-} ]]; then
  for dir in "$HOME/.cache/torch/hub/checkpoints" "$PWD/weights" "$PWD/checkpoints" "${DINOV3_REPO:-../dinov3}/weights" "$PWD/../weights"; do
    file="$dir/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    if [[ -f "$file" ]]; then export DINOV3_WEIGHTS="$file"; break; fi
  done
fi
exec python -u -B -m "$M" "$@"
