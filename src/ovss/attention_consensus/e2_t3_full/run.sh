#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py ]] || { echo 'Run from ConsensusAlign repository root'; exit 1; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M=ovss.attention_consensus
T=$M.e2_t3_full
BASE_RUN=src/ovss/attention_consensus/e2_t3/run.sh
MODE=${MODE:-full}
OVERLAP_RATIO=${OVERLAP_RATIO:-1.0}
EXPECTED_IMAGES=${EXPECTED_IMAGES:-82783}
# Validate protocol and canonicalize directory tags without loading model libraries.
tag=$(python - "$MODE" "$OVERLAP_RATIO" <<'PY'
import math,sys
mode=sys.argv[1]; r=float(sys.argv[2])
if mode not in ('full','half') or not math.isfinite(r) or not 0<=r<=1 or (mode=='full' and r!=1):
    raise SystemExit('Invalid MODE/OVERLAP_RATIO: full needs 1; half allows [0,1]')
print('e2_t3_full' if mode=='full' else 'e2_t3_half_o'+repr(r))
PY
)
export MANIFEST_ROOT=${MANIFEST_ROOT:-configs/attention_consensus_e2_t3}
export OUT_ROOT=${OUT_ROOT:-outputs/ah_consensusalign_multiview/$tag}
export SEED_INDICES=${SEED_INDICES:-0}
# Avoid accidental reuse/overwrite of the baseline outputs.
python - "$OUT_ROOT" <<'PY'
from pathlib import Path
import sys
base=Path('outputs/ah_consensusalign_multiview/e2_t3').resolve()
out=Path(sys.argv[1]).resolve()
if out==base or base in out.parents or out in base.parents:
    raise SystemExit('OUT_ROOT must be separate from the baseline output directory')
PY
mkdir -p "$OUT_ROOT/logs"
fit() {
  local stage=$1 seed=$2
  local extra=()
  [[ "$stage" != check ]] || extra+=(--check-only)
  python -m "$T.train" --manifest "$MANIFEST_ROOT/train/e2_t3.json" \
    --output "$OUT_ROOT/seed_$seed/model.pt" --seed-index "$seed" \
    --mode "$MODE" --overlap-ratio "$OVERLAP_RATIO" --expected-images "$EXPECTED_IMAGES" \
    --latent-dim 768 --weighting uniform --clusters 30 --restarts 30 --batch-size 10000 --iterations 100 \
    --workers "${WP_WORKERS:-4}" --threads "${WP_THREADS:-4}" "${extra[@]}" 2>&1 | tee "$OUT_ROOT/logs/${stage}_seed_$seed.log"
}
case "${1:-}" in
  prepare)
    # Existing caches are authoritative; no re-extraction and no duplicate tensors.
    [[ -f "$MANIFEST_ROOT/train/e2_t3.json" ]] || { echo "Missing E2-T3 train manifest. Run original prepare or this script extract first."; exit 1; }
    [[ -f "$MANIFEST_ROOT/val/e2_t3.json" ]] || { echo "Missing E2-T3 val manifest. Run original prepare or this script extract first."; exit 1; }
    fit check 0
    python - "$MANIFEST_ROOT/val/e2_t3.json" "$MANIFEST_ROOT/train/e2_t3.json" <<'PY'
from pathlib import Path
import sys
from consensusalign.data import read_manifest
from ovss.attention_consensus.common import validate_manifest_identity, resolve_index_path, read_index
p=Path(sys.argv[1]); m=read_manifest(p); rows,_=validate_manifest_identity(p,m)
if m.get('experiment')!='e2_t3' or m.get('layout')!='paired-corpus':
    raise ValueError('Wrong validation manifest')
train=Path(sys.argv[2]); ti=read_index(resolve_index_path(train,read_manifest(train)))
if set(ti['image_ids']) & {str(r['image_id']) for r in rows}:
    raise ValueError('Train/validation image IDs overlap')
print('Paired validation manifest verified:',len(rows),'images')
PY
    ;;
  extract) bash "$BASE_RUN" prepare ;;
  check) for seed in $SEED_INDICES; do fit check "$seed"; done ;;
  train) for seed in $SEED_INDICES; do fit train "$seed"; done ;;
  alignment|classes|ovss|summary) bash "$BASE_RUN" "$1" ;;
  all) for stage in prepare train alignment classes ovss summary; do bash "$0" "$stage"; done ;;
  *) echo 'Usage: run.sh {prepare|extract|check|train|alignment|classes|ovss|summary|all}'; exit 2 ;;
esac
