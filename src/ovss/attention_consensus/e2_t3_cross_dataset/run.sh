#!/usr/bin/env bash
set -euo pipefail
[[ -f src/consensusalign/core.py ]] || { echo 'Run from ConsensusAlign repository root'; exit 1; }
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M=ovss.attention_consensus
T=$M.e2_t3_cross_dataset
HERE=src/ovss/attention_consensus/e2_t3_cross_dataset
E2=src/ovss/attention_consensus/e2_t3/run.sh
STAGE=${1:-}
SAMPLES=${SAMPLES:-20000}
DATA_SEED=${DATA_SEED:-123}
WORK=${WORK:-data/ovss/attention_consensus_e2_t3_cross_dataset/n${SAMPLES}_data${DATA_SEED}}
OUT_ROOT=${OUT_ROOT:-outputs/ah_consensusalign_multiview/e2_t3_cross_dataset/n${SAMPLES}_data${DATA_SEED}}
DATA_ROOT=${DATA_ROOT:-data}
TRAIN_MANIFEST=${TRAIN_MANIFEST:-configs/attention_consensus_e2_t3/train/e2_t3.json}
VAL_MANIFEST=${VAL_MANIFEST:-configs/attention_consensus_e2_t3/val/e2_t3.json}
ADE_TRAIN=${ADE_TRAIN:-$DATA_ROOT/ade/ADEChallengeData2016/images/training}
ADE_VAL=${ADE_VAL:-$DATA_ROOT/ade/ADEChallengeData2016/images/validation}
DEVICE=${DEVICE:-cuda:0}
SEED_INDICES=${SEED_INDICES:-0}
ARMS=${ARMS:-'disjoint cross_dataset'}
BENCHMARKS=${BENCHMARKS:-'voc20 voc21 context59 context60 ade150 coco_stuff171 cityscapes'}
WP_BATCH_SIZE=${WP_BATCH_SIZE:-10000}
WP_ITERATIONS=${WP_ITERATIONS:-100}
WP_CLUSTERS=${WP_CLUSTERS:-30}
WP_RESTARTS=${WP_RESTARTS:-30}
LATENT_DIM=${LATENT_DIM:-768}
WP_WORKERS=${WP_WORKERS:-4}
WP_THREADS=${WP_THREADS:-4}
MAX_IMAGES=${MAX_IMAGES:-0}
[[ ${PAMR:-0} == 0 && -z ${BG_THRESHOLD:-} ]] || { echo 'Step17 primary protocol fixes PAMR=0 and original text background'; exit 2; }
mkdir -p "$WORK" "$OUT_ROOT/logs"
run() { local tag=$1; shift; "$@" 2>&1 | tee "$OUT_ROOT/logs/$tag.log"; }
for arm in $ARMS; do case "$arm" in disjoint|full|cross_dataset) ;; *) echo "Unknown arm: $arm"; exit 2;; esac; done
plan() {
  : "${COCO_TRAIN_JSON:?Set COCO_TRAIN_JSON (captions_train2014.json)}"
  : "${COCO_VAL_JSON:?Set COCO_VAL_JSON (captions_val2014.json)}"
  : "${COCO_TRAIN_IMAGES:?Set COCO_TRAIN_IMAGES (train2014 directory)}"
  : "${COCO_VAL_IMAGES:?Set COCO_VAL_IMAGES (val2014 directory)}"
  run plan python -m "$T.prepare_data" plan --work "$WORK" --train-manifest "$TRAIN_MANIFEST" --val-manifest "$VAL_MANIFEST" \
      --coco-train-json "$COCO_TRAIN_JSON" --coco-val-json "$COCO_VAL_JSON" --coco-train-images "$COCO_TRAIN_IMAGES" --coco-val-images "$COCO_VAL_IMAGES" \
      --ade-train "$ADE_TRAIN" --ade-val "$ADE_VAL" --data-root "$DATA_ROOT" --samples "$SAMPLES" --data-seed "$DATA_SEED"
}
check_plan() {
  python - "$WORK" "$SAMPLES" "$DATA_SEED" "$DATA_ROOT" <<'PY'
import sys
from pathlib import Path
from ovss.attention_consensus.e2_t3_cross_dataset.prepare_data import read_plan
r=read_plan(sys.argv[1])
if r['samples_per_modality']!=int(sys.argv[2]) or r['data_seed']!=int(sys.argv[3]) or Path(r['data_root'])!=Path(sys.argv[4]).resolve():
    raise ValueError('WORK plan does not match SAMPLES/DATA_SEED/DATA_ROOT')
PY
}
extract_ade() {
  check_plan
  local settings
  settings=$(python - "$WORK" <<'PY'
import sys
from ovss.attention_consensus.e2_t3_cross_dataset.prepare_data import read_plan, verify_ade_inventory
r=read_plan(sys.argv[1]); verify_ade_inventory(r); s=r['train']['features']['vision/dinov2_b_head00']['settings']
for v in (r['indices']['ade']['path'],r['ade_train_root'],s['model_name'],s['hub_repo'],s['image_size']):
    if v is None: raise ValueError('Missing original DINO setting')
    print(v)
PY
)
  mapfile -t fields <<< "$settings"
  run extract_ade python -m "$M.extraction.extract_dino_attention" --image-index "${fields[0]}" --image-root "${fields[1]}" \
      --model-name "${fields[2]}" --hub-repo "${fields[3]}" --image-size "${fields[4]}" \
      --out-dir "$WORK/features/ade" --device "$DEVICE" --batch-size "${BATCH_SIZE:-16}" --workers "${EXTRACT_WORKERS:-8}"
}
case "$STAGE" in
  plan) plan ;;
  extract) extract_ade ;;
  materialize) check_plan; run materialize python -m "$T.prepare_data" materialize --work "$WORK" ;;
  prepare)
    if [[ ! -f "$WORK/plan.json" ]]; then plan; else echo "Reusing immutable plan: $WORK/plan.json"; fi
    extract_ade; run materialize python -m "$T.prepare_data" materialize --work "$WORK" ;;
  check) check_plan; run check python -m "$T.prepare_data" check --work "$WORK" ;;
  train)
    check_plan
    for arm in $ARMS; do for seed in $SEED_INDICES; do
      run "train_${arm}_${seed}" python -m "$T.train" --manifest "$WORK/manifests/$arm.json" --output "$OUT_ROOT/$arm/seed_$seed/model.pt" \
        --seed-index "$seed" --latent-dim "$LATENT_DIM" --weighting uniform --clusters "$WP_CLUSTERS" --restarts "$WP_RESTARTS" \
        --batch-size "$WP_BATCH_SIZE" --iterations "$WP_ITERATIONS" --workers "$WP_WORKERS" --threads "$WP_THREADS"
    done; done ;;
  alignment)
    check_plan
    for arm in $ARMS; do
      # shellcheck disable=SC2086
      run "alignment_$arm" python -m "$T.evaluate" alignment --work "$WORK" --output-root "$OUT_ROOT" --arm "$arm" --seeds $SEED_INDICES --block-size "${BLOCK_SIZE:-256}"
    done ;;
  classes)
    # Class features are identical for all arms, encode once with the original runner.
    OUT_ROOT="$OUT_ROOT/shared" DEVICE="$DEVICE" BENCHMARKS="$BENCHMARKS" PAMR=0 BG_THRESHOLD='' bash "$E2" classes ;;
  ovss)
    check_plan
    [[ -d "$OUT_ROOT/shared/text" ]] || { echo 'Run classes first'; exit 1; }
    shared=$(realpath "$OUT_ROOT/shared/text")
    for arm in $ARMS; do
      # shellcheck disable=SC2086
      run "ovss_check_$arm" python -m "$T.evaluate" ovss-check --work "$WORK" --output-root "$OUT_ROOT" --arm "$arm" --seeds $SEED_INDICES --benchmarks $BENCHMARKS --data-root "$DATA_ROOT"
      mkdir -p "$OUT_ROOT/$arm"
      link="$OUT_ROOT/$arm/text"
      if [[ -e "$link" || -L "$link" ]]; then
        [[ $(realpath "$link") == "$shared" ]] || { echo "Unexpected class cache: $link"; exit 1; }
      else ln -s "$shared" "$link"; fi
      OUT_ROOT="$OUT_ROOT/$arm" DEVICE="$DEVICE" DATA_ROOT="$DATA_ROOT" SEED_INDICES="$SEED_INDICES" BENCHMARKS="$BENCHMARKS" \
        PAMR=0 BG_THRESHOLD='' MAX_IMAGES="$MAX_IMAGES" SKIP_EXISTING=0 bash "$E2" ovss
      if [[ "$MAX_IMAGES" == 0 ]]; then
        run "ovss_record_$arm" python -m "$T.evaluate" ovss-record --work "$WORK" --output-root "$OUT_ROOT" --arm "$arm" --seeds $SEED_INDICES --benchmarks $BENCHMARKS --data-root "$DATA_ROOT"
      fi
    done ;;
  summary)
    check_plan
    # shellcheck disable=SC2086
    python -m "$T.summarize" --work "$WORK" --output-root "$OUT_ROOT" --seeds $SEED_INDICES ;;
  *) echo "Usage: $HERE/run.sh {plan|extract|materialize|prepare|check|train|alignment|classes|ovss|summary}"; exit 2;;
esac
