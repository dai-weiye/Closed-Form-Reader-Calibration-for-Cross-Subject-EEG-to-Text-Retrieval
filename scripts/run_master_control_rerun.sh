#!/bin/zsh
# Fill the master controls table: semantic length/fixation/duration and EEG-only length.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

OUT=results/artifact_controls
LOGS=$OUT/master_logs
mkdir -p "$LOGS"

BASE=(--config configs/anchor_recipe.yaml --split test --pool all --topm 100
      --word-map support --test-support all --subj-norm --len-source eeg
      --len-scale 1.0 --order-window 1 --decode f1 --f1-tau 0.05)
SEM=(--beta 1 --gamma 0.2 --order-weight 0.1 --f1-lambda 0)
A0=(--beta 0.85 --gamma 0.2 --order-weight 0.3 --f1-lambda 0.6)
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

run SEM_LEN "${SEM[@]}" --shuffle-mode length &
run SEM_FIX "${SEM[@]}" --shuffle-mode fix &
run SEM_DUR "${SEM[@]}" "${DUR[@]}" &
wait
run A0_LEN "${A0[@]}" --shuffle-mode length &
wait
echo MASTER_RERUN_DONE
