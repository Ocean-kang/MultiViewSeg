#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export DEVICE="${DEVICE:-cuda:0}" SEED_INDICES="${SEED_INDICES:-0}"
export PAMR="${PAMR:-0}" MAX_IMAGES="${MAX_IMAGES:-0}" SKIP_EXISTING="${SKIP_EXISTING:-0}"
export NUM_PAIRS=0
if [[ "${1:-}" == test ]]; then
  exec python "$here/test_cluster.py"
fi
exec python -u "$here/experiment.py" "${1:-check}"
