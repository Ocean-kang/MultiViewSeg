#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py ]] || { echo "Run in the repository root" >&2; exit 2; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
exec python -u -m ovss.attention_consensus.e2_t3_temperature "$@"
