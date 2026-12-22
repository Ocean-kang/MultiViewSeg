#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py ]] || { echo 'Run from the ConsensusAlign repository root' >&2; exit 2; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
exec python -u -m ovss.attention_consensus.e2_t3_fast "$@"
