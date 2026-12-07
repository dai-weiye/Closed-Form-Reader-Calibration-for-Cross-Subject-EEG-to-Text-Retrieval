#!/bin/zsh
# One-at-a-time stream-weight sensitivity for the fusion (test folds, fixed
# remaining weights). Descriptive: the operating point is not reselected.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/weight_sweep
mkdir -p "$OUT"

run() {
  local tag=$1; shift
  for f in 0 1 2 3 4 5; do
    python scripts/wbag_decode.py --config configs/anchor_recipe.yaml \
      --split test --folds "$f" --pool all --beta 0.85 \
      --word-map support --test-support all \
      --subj-norm --len-source eeg --len-scale 1.0 \
      --order-weight 0.3 --order-window 1 --gamma 0.2 \
      --decode f1 --f1-tau 0.05 --f1-lambda 0.6 \
      --word-prior-alpha 0.5 "$@" --out-tag "_$tag" \
      > "$OUT/${tag}_fold${f}.log" 2>&1
  done
  mkdir -p "$OUT/$tag"
  for f in 0 1 2 3 4 5; do
    cp outputs/anchor_recipe/fold$f/*_${tag}.json "$OUT/$tag/fold$f.json"
  done
  echo "done $tag"
}

# each line: tag | extra args
SPECS=(
  "WSBETA05|--beta 0.5"
  "WSBETA07|--beta 0.7"
  "WSBETA095|--beta 0.95"
  "WSORDER00|--order-weight 0.0"
  "WSORDER045|--order-weight 0.45"
  "WSORDER06|--order-weight 0.6"
  "WSLAM03|--f1-lambda 0.3"
  "WSLAM045|--f1-lambda 0.45"
  "WSLAM09|--f1-lambda 0.9"
  "WSGAMMA00|--gamma 0.0"
  "WSGAMMA01|--gamma 0.1"
  "WSGAMMA04|--gamma 0.4"
  "WSALPHA00|--word-prior-alpha 0.0"
  "WSALPHA025|--word-prior-alpha 0.25"
  "WSALPHA075|--word-prior-alpha 0.75"
)

i=0
for spec in "${SPECS[@]}"; do
  tag="${spec%%|*}"; args="${spec#*|}"
  eval "run $tag $args" &
  i=$((i+1))
  if (( i % 2 == 0 )); then wait; fi
done
wait
echo SWEEPS_DONE
