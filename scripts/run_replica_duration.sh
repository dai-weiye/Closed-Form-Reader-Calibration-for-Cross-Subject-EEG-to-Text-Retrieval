#!/bin/zsh
# Run the reading-time-matched trial-EEG control on the two independent
# six-fold manifests, for pooled fold-level inference.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=results/artifact_controls/replica_dur
LOGS=$OUT/logs
mkdir -p "$LOGS"

BASE=(--split test --pool all --topm 100 --word-map support --test-support all
      --subj-norm --len-source eeg --len-scale 1.0 --order-window 1
      --decode f1 --f1-tau 0.05 --beta 0.85 --gamma 0.2 --order-weight 0.3
      --f1-lambda 0.6 --shuffle-mode duration --duration-bin 200
      --reading-time-file data/reading_times.pkl)

dump_one() {
  local cfg=$1 f=$2 dir=$3
  mkdir -p "outputs/$dir/fold$f"
  python scripts/calib_decode.py --config "configs/$cfg.yaml" --fold "$f" \
    --split test --topm 100 \
    --out "outputs/$dir/fold$f/calib_decode_test_topm100_dump.json" \
    > "$LOGS/${dir}_dump_fold${f}.log" 2>&1
  echo "dump $dir fold$f"
}

decode_one() {
  local cfg=$1 f=$2 dir=$3 tag=$4
  python scripts/wbag_decode.py --config "configs/$cfg.yaml" "${BASE[@]}" \
    --folds "$f" --out-tag "_$tag" > "$LOGS/${dir}_${tag}_fold${f}.log" 2>&1
  mkdir -p "$OUT/$dir"
  cp "outputs/$dir/fold$f/"*"_${tag}.json" "$OUT/$dir/fold$f.json"
  echo "decode $dir fold$f"
}

i=0
for spec in "split777 1" "split777 2" "split777 3" "split777 4" "split777 5" \
            "split2027 0" "split2027 1" "split2027 2" "split2027 3" \
            "split2027 4" "split2027 5"; do
  set -- ${=spec}
  dump_one "$1" "$2" "$1" &
  i=$((i+1))
  if (( i % 3 == 0 )); then wait; fi
done
wait

i=0
for spec in "split777 0" "split777 1" "split777 2" "split777 3" "split777 4" \
            "split777 5" "split2027 0" "split2027 1" "split2027 2" \
            "split2027 3" "split2027 4" "split2027 5"; do
  set -- ${=spec}
  decode_one "$1" "$2" "$1" A0DUR &
  i=$((i+1))
  if (( i % 3 == 0 )); then wait; fi
done
wait
echo REPLICA_DUR_DONE
