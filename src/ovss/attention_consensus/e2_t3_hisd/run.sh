#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
base=src/ovss/attention_consensus/e2_t3/run.sh
[[ -f $base ]] || { echo 'Run at repo root with e2_t3 installed'; exit 1; }
module=ovss.attention_consensus.e2_t3_hisd
scope=${SCOPE:-global}
k=${K:-5}
[[ $scope == global || $scope == instance ]] && [[ $k =~ ^([2-9]|1[012])$ ]] || exit 2
root=${OUT_ROOT:-outputs/ovss/e2_t3_hisd}
root=$(realpath -m "$root")
[[ $root == "$(realpath outputs)"/* ]] || { echo 'Choose OUT_ROOT under outputs/'; exit 2; }
group="$root/${scope}_k$k"
export BENCHMARKS=${BENCHMARKS:-"voc20 context59 coco_stuff171 ade150"}
export PAMR=${PAMR:-0} SKIP_EXISTING=${SKIP_EXISTING:-1}
export DEVICE=${DEVICE:-cuda:0}
manifest=${MANIFEST_ROOT:-configs/attention_consensus_e2_t3}
read -ra seeds <<< "${SEED_INDICES:-0}"
read -ra modes <<< "${MODES:-min random max}"
for m in "${modes[@]}"; do [[ $m =~ ^(all|min|max|random[0-9]*)$ ]] || exit 2; done
case ${1:-} in
  test) python -m "$module.test_hisd";;
  prepare|classes) OUT_ROOT="$root/shared" bash "$base" "$1";;
  all)
    for step in select train alignment classes ovss summary; do bash "$0" "$step"; done;;
  summary) python -m "$module.summary" "$group";;
  select|train|alignment|ovss)
    for i in "${seeds[@]}"; do
      [[ $i =~ ^[0-4]$ ]] || exit 2
      dir="$group/seed_$i"
      if [[ $1 == select ]]; then
        pending=()
        for m in "${modes[@]}"; do
          [[ -s "$dir/$m/val/e2_t3.json" && -s "$dir/$m/selection.json" ]] || pending+=("$m")
        done
        if (( ${#pending[@]} )); then python -m "$module.select_heads" "$manifest" "$dir" "$i" "$k" "$scope" "${pending[@]}"; fi
        continue
      fi
      for m in "${modes[@]}"; do
        d="$dir/$m"
        [[ -s "$d/val/e2_t3.json" ]] || { echo "Run select first for $d"; exit 1; }
        if [[ $1 == ovss ]]; then
          [[ -d "$root/shared/text" ]] || { echo 'Run classes first'; exit 1; }
          if [[ ! -e "$d/text" ]]; then ln -s "$root/shared/text" "$d/text"; fi
          runner=src/ovss/attention_consensus/e2_t3_hisd/ovss.sh
        else
          runner=$base
        fi
        SEED_INDICES="$i" MANIFEST_ROOT="$d" OUT_ROOT="$d" bash "$runner" "$1"
      done
    done;;
  *) echo 'Usage: run.sh test|prepare|select|train|alignment|classes|ovss|summary|all'; exit 2;;
esac
