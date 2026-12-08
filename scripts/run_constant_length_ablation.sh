#!/bin/zsh
# Constant-length ablation: replace the trial's fixation-derived word count
# with the reader's support mean length (--len-source support).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

OUT=results/artifact_controls
LOGS=$OUT/constlen_logs
mkdir -p "$LOGS"

BASE=(--config configs/anchor_recipe.yaml --split test --pool all --topm 100
      --word-map support --test-support all --subj-norm
      --len-source support --len-scale 1.0 --order-window 1
      --decode f1 --f1-tau 0.05)
A0=(--beta 0.85 --gamma 0.2 --order-weight 0.3 --f1-lambda 0.6)
FUS=(--word-prior-alpha 0.5)
DUR=(--shuffle-mode duration --duration-bin 200 --reading-time-file data/reading_times.pkl)

run() {
  local tag=$1; shift
  for f in 0 1 2 3 4 5; do
    python scripts/wbag_decode.py "${BASE[@]}" --folds "$f" "$@" \
      --out-tag "_$tag" > "$LOGS/${tag}_fold${f}.log" 2>&1
  done
  mkdir -p "$OUT/$tag"
  for f in 0 1 2 3 4 5; do
    cp outputs/anchor_recipe/fold$f/*_${tag}.json "$OUT/$tag/fold$f.json"
  done
  echo "done $tag"
}

run A0C_GLOBAL "${A0[@]}" &
run A0C_LEN "${A0[@]}" --shuffle-mode length &
run A0C_FIX "${A0[@]}" --shuffle-mode fix &
run A0C_DUR "${A0[@]}" "${DUR[@]}" &
wait
run FUSC_GLOBAL "${FUS[@]}" &
run FUSC_LEN "${FUS[@]}" --shuffle-mode length &
run FUSC_FIX "${FUS[@]}" --shuffle-mode fix &
run FUSC_DUR "${FUS[@]}" "${DUR[@]}" &
wait
echo CONSTLEN_DONE
