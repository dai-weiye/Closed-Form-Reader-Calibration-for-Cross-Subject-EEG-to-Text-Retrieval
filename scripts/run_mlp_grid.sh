#!/bin/zsh
# Validation-set hyperparameter grid for the reader-MLP word map.
# Selection is on validation readers only; the chosen config is rerun on test.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

OUT=results/modelclass_grid
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/val" "$OUT/test"

BASE=(--config configs/anchor_recipe.yaml --pool all --topm 50
      --beta 1 --gamma 0.2 --len-source eeg --word-map support
      --support-features mlp --subj-norm --subj-norm-k 50
      --order-weight 0.1 --order-window 1 --head mlp --decode score)

run_one() {
  local split=$1 tag=$2 hidden=$3 epochs=$4
  for f in 0 1 2 3 4 5; do
    python scripts/wbag_decode.py "${BASE[@]}" --split "$split" --folds "$f" \
      --hidden "$hidden" --epochs "$epochs" \
      --out-tag "_$tag" > "$LOGS/${tag}_${split}_fold${f}.log" 2>&1
  done
  for f in 0 1 2 3 4 5; do
    mkdir -p "$OUT/$split/fold$f"
    cp outputs/anchor_recipe/fold$f/calib_decode_${split}*_${tag}.json \
       "$OUT/$split/fold$f/$tag.json"
  done
  echo "done $split $tag"
}

run_one val MLPG_h512e40 512 40 &
run_one val MLPG_h1024e40 1024 40 &
wait
echo MLP_GRID_VAL_DONE
