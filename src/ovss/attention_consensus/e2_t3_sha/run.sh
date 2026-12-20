#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
M=ovss.attention_consensus.e2_t3_sha
T=ovss.attention_consensus.e2_t3
orig=src/ovss/attention_consensus/e2_t3/run.sh
here=src/ovss/attention_consensus/e2_t3_sha
root=${SHA_ROOT:-outputs/ah_consensusalign_multiview/step19_sha}
base=${BASE:-data/ovss/attention_consensus}
text=${TEXT_ROOT:-data/ovss/attention_consensus_e2_t3}
baseline=${BASELINE_ROOT:-outputs/ah_consensusalign_multiview/e2_t3}
export DEVICE=${DEVICE:-cuda:0} SEED_INDICES=${SEED_INDICES:-0}
export BENCHMARKS=${BENCHMARKS:-"voc20 context59 coco_stuff171 ade150"}
export OUT_ROOT="$root/fit" MANIFEST_ROOT="$root/manifests"
arms=${ARMS:-"A0 A1 A2 A3"}
limit=${MAX_IMAGES:-0}
case ${1:-} in
test) python -m "$M.test_sha";;
summary) python "$here/summary.py" "$root";;
check|prepare)
  [[ -f $orig && -f src/consensusalign/core.py ]] || { echo "Missing E2-T3"; exit 1; }
  python -m "$M.test_sha"
  SHA_ARM=A3 python -m "$M.evaluate" --help >/dev/null
  for split in ${SPLITS:-train val}; do
    index="$base/$split/${split}_index.json"
    mp="$base/$split/features/mpnet_captions.pt"
    [[ -f $mp ]] || mp="$text/$split/mpnet_captions.pt"
    clip="$text/$split/clip_vitl14_captions.pt"
    rob="$text/$split/distilroberta_captions.pt"
    for f in "$index" "$mp" "$clip" "$rob"; do
      [[ -s $f ]] || { echo "Missing $f"; exit 1; }
    done
    if [[ $split == train ]]; then im=${TRAIN_IMAGES:-}; else im=${VAL_IMAGES:-}; fi
    im=$(python "$here/images.py" "$index" "$im" "$split")
    echo "$split images: $im"
    [[ $1 == prepare ]] || continue
    heads="$root/cache/$split"
    mkdir -p "$MANIFEST_ROOT/$split" "$root/logs"
    python -m "$M.extract" --image-index "$index" --image-root "$im" --out-dir "$heads" \
      --device "$DEVICE" --batch-size "${BATCH_IMAGES:-8}" --workers "${WORKERS:-4}" 2>&1 | tee "$root/logs/$split.log"
    python -m "$T.build_manifest" --image-index "$index" --heads-dir "$heads" --mpnet "$mp" \
      --clip "$clip" --distilroberta "$rob" --out "$MANIFEST_ROOT/$split/e2_t3.json"
  done;;
train|alignment|classes) bash "$orig" "$1";;
ovss)
  for arm in $arms; do
    case $arm in A0|A1) fit=$baseline;; A2|A3) fit=$OUT_ROOT;; *) exit 2;; esac
    for seed in $SEED_INDICES; do
      model="$fit/seed_$seed/model.pt"
      [[ -s $model ]] || { echo "Missing $model"; exit 1; }
      d="$root/$arm/seed_$seed"
      mkdir -p "$d"
      for ds in $BENCHMARKS; do
        case $ds in
          voc20|voc21) cfg="$ds.json";;
          context59|context60|coco_stuff171|cityscapes|ade150) cfg="$ds.local.json";;
          *) echo "Unknown benchmark $ds"; exit 2;;
        esac
        target="$d/${ds}_dense.json"
        if [[ $limit != 0 ]]; then target="$d/${ds}_smoke_$limit.json"; fi
        if [[ ${SKIP_EXISTING:-1} == 1 && -s $target ]]; then echo "Skip $target"; continue; fi
        SHA_ARM=$arm python -m "$M.evaluate" --model "$model" --text-dir "$OUT_ROOT/text/$ds" \
          --dataset-config "src/ovss/configs/$cfg" --data-root "${DATA_ROOT:-data}" --device "$DEVICE" \
          --crop-batch-size "${CROP_BATCH_SIZE:-2}" --max-images "$limit" --pamr 0 --out "$target" 2>&1 | tee "${target%.json}.log"
      done
    done
  done;;
all) for stage in prepare train alignment classes ovss summary; do bash "$here/run.sh" "$stage"; done;;
*) echo "Stages: test check prepare train alignment classes ovss summary all"; exit 2;;
esac
