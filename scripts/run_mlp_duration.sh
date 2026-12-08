#!/bin/zsh
# Reading-time-matched donor control for the validation-selected reader MLP.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

OUT=results/modelclass_grid/test_duration
LOGS=results/modelclass_grid/logs
mkdir -p "$LOGS" "$OUT"

BASE=(--config configs/anchor_recipe.yaml --split test --pool all --topm 50
      --beta 1 --gamma 0.2 --len-source eeg --word-map support
      --support-features mlp --subj-norm --subj-norm-k 50
      --order-weight 0.1 --order-window 1 --head mlp --decode score
      --hidden 512 --epochs 40 --shuffle-mode duration --duration-bin 200
      --reading-time-file data/reading_times.pkl)

for f in 0 1 2 3 4 5; do
  python scripts/wbag_decode.py "${BASE[@]}" --folds "$f" \
    --out-tag _MLPDUR_512e40 > "$LOGS/MLPDUR_512e40_fold${f}.log" 2>&1
done
for f in 0 1 2 3 4 5; do
  mkdir -p "$OUT/fold$f"
  cp outputs/anchor_recipe/fold$f/calib_decode_test*_MLPDUR_512e40.json \
     "$OUT/fold$f/MLPDUR_512e40.json"
done
echo MLP_DURATION_DONE
