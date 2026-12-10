#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
: "${CA_MODEL:?set CA_MODEL to attached zero-anchor model}"
: "${IMAGE_ROOT:?set IMAGE_ROOT to COCO train2014}"
DEVICE=${DEVICE:-cuda:0}; OUT_ROOT=${OUT_ROOT:-outputs/consensus_atas}; SEED=${SEED:-0}
VISION_NAME=${VISION_NAME:-dinov2_b448_reg}; POOLING=${POOLING:-mean}; PREPROCESSING=${PREPROCESSING:-normalized}
ARMS=${ARMS:-00 01 02 04 09}; LIMIT=${LIMIT:-5000}; EPOCHS=${EPOCHS:-5}; BATCH_SIZE=${BATCH_SIZE:-8}; AMP=${AMP:-off}
BENCHMARKS=${BENCHMARKS:-voc20 context59 coco_stuff171 ade150}; TEXT_ROOT=${TEXT_ROOT:-outputs/consensus_atas/text}; DATA_ROOT=${DATA_ROOT:-data}
STAGE=${STAGE:-all}; PAMR=${PAMR:-0}; MAX_IMAGES=${MAX_IMAGES:-0}
if [[ ${CONFIRM_UNPAIRED:-0} != 1 ]]; then echo 'Set CONFIRM_UNPAIRED=1 only after verifying zero anchors and encoder/pooling provenance'; exit 2; fi
base=(--ca-model "$CA_MODEL" --vision-name "$VISION_NAME" --pooling "$POOLING" --preprocessing "$PREPROCESSING" --device "$DEVICE" --confirm-unpaired)
[[ -z ${HUB_REPO:-} ]] || base+=(--hub-repo "$HUB_REPO")
[[ -z ${MODEL_NAME:-} ]] || base+=(--model-name "$MODEL_NAME")
data=(--image-root "$IMAGE_ROOT" --seed "$SEED" --limit "$LIMIT" --batch-size "$BATCH_SIZE" --amp "$AMP")
[[ -z ${IMAGE_INDEX:-} ]] || data+=(--image-index "$IMAGE_INDEX")
for arm in $ARMS; do
  run="$OUT_ROOT/$PREPROCESSING/$POOLING/atas_$arm/seed_$SEED"
  mkdir -p "$run"
  if [[ $STAGE == train || $STAGE == all ]]; then
    extra=(); [[ ${RESUME:-0} != 1 || ! -f $run/model.pt || $arm == 00 ]] || extra+=(--resume)
    [[ -z ${CACHE:-} || ! $arm =~ ^0[12]$ ]] || extra+=(--cache "$CACHE")
    if [[ $arm != 00 || ! -f $run/model.pt ]]; then
      python -m ovss.consensus_atas.train train "${base[@]}" "${data[@]}" --arm "$arm" --out "$run" --epochs "$EPOCHS" --last-blocks "${LAST_BLOCKS:-1}" --accum "${ACCUM:-1}" --affinity-sample "${AFFINITY_SAMPLE:-0}" "${extra[@]}" 2>&1 | tee -a "$run/train.log"
    fi
  fi
  if [[ $STAGE == eval || $STAGE == all ]]; then
    for bench in $BENCHMARKS; do
      cfg="src/ovss/configs/$bench.json"; [[ ! -f src/ovss/configs/$bench.local.json ]] || cfg="src/ovss/configs/$bench.local.json"
      text="$TEXT_ROOT/${bench}_mpnet.pt"
      if [[ ! -f $text || ! -f $text.meta.json ]]; then python -m ovss.encode_text --dataset-config "$cfg" --out "$text" --device "$DEVICE"; fi
      extra=(); [[ $PAMR != 1 ]] || extra+=(--pamr-module "${PAMR_MODULE:?set PAMR_MODULE}")
      python -m ovss.consensus_atas.evaluate "${base[@]}" --model "$run/model.pt" --text-features "$text" --dataset-config "$cfg" --data-root "$DATA_ROOT" --out "$run/${bench}_pamr${PAMR}_max${MAX_IMAGES}.json" --amp "$AMP" --pamr "$PAMR" --max-images "$MAX_IMAGES" "${extra[@]}" 2>&1 | tee -a "$run/eval.log"
    done
  fi
done
