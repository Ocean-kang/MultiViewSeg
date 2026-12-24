#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py && -f src/ovss/attention_consensus/e2_t3_fast/ovss.py ]] || {
    echo "Run from repo root with e2_t3_fast installed." >&2
    exit 2
}
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec python -B -u -m ovss.attention_consensus.gt_proto "$@"
