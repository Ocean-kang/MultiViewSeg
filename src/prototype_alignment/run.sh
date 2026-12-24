#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == selftest ]]; then
    shift
    exec python -u -m prototype_alignment.selftest "$@"
fi
exec python -u -m prototype_alignment "$@"
