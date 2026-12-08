#!/bin/zsh
# Validation-time one-at-a-time sweep around the fusion operating point.
# Purpose: compare R-1F selection with concordance selection (test untouched).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/val_sweep
mkdir -p "$OUT"

run() {
  local tag=$1; shift
  for f in 0 1 2 3 4 5; do
    python scripts/wbag_decode.py --config configs/anchor_recipe.yaml \
      --split val --folds "$f" --pool all --beta 0.85 \
      --word-map support --test-support all \
      --subj-norm --len-source eeg --len-scale 1.0 \
      --order-weight 0.3 --order-window 1 --gamma 0.2 \
      --decode f1 --f1-tau 0.05 --f1-lambda 0.6 \
      --word-prior-alpha 0.5 --shuffle-mode length "$@" --out-tag "_$tag" \
      > "$OUT/${tag}_fold${f}.log" 2>&1
  done
  mkdir -p "$OUT/$tag"
  for f in 0 1 2 3 4 5; do
    cp outputs/anchor_recipe/fold$f/*_${tag}.json "$OUT/$tag/fold$f.json"
  done
  echo "done $tag"
}

SPECS=(
  "WVDEF|"
  "WVBETA07|--beta 0.7"
  "WVBETA095|--beta 0.95"
  "WVOMEGA00|--order-weight 0.0"
  "WVOMEGA06|--order-weight 0.6"
  "WVLAM045|--f1-lambda 0.45"
  "WVLAM09|--f1-lambda 0.9"
  "WVALPHA00|--word-prior-alpha 0.0"
  "WVALPHA025|--word-prior-alpha 0.25"
  "WVALPHA075|--word-prior-alpha 0.75"
)

i=0
for spec in "${SPECS[@]}"; do
  tag="${spec%%|*}"; args="${spec#*|}"
  eval "run $tag $args" &
  i=$((i+1))
  if (( i % 3 == 0 )); then wait; fi
done
wait
echo VAL_SWEEP_DONE
