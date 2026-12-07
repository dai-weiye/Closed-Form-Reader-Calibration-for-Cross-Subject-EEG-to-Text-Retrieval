#!/bin/zsh
# Frontal-electrode artifact controls: six-fold decodes on posterior-only EEG.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

KEEP26=$(python3 -c "import json;m=json.load(open('data/zuco_channel_masks.json'));d=set(m['frontal26']['indices']);print(','.join(str(i) for i in range(105) if i not in d))")
KEEP16=$(python3 -c "import json;m=json.load(open('data/zuco_channel_masks.json'));d=set(m['frontal16']['indices']);print(','.join(str(i) for i in range(105) if i not in d))")

OUT=results/artifact_controls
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
      "$@" --out-tag "_$tag" > "$OUT/${tag}_fold${f}.log" 2>&1
  done
  mkdir -p "$OUT/$tag"
  for f in 0 1 2 3 4 5; do
    cp outputs/anchor_recipe/fold$f/*_${tag}.json "$OUT/$tag/fold$f.json"
  done
  echo "done $tag"
}

DUR=(--shuffle-mode duration --duration-bin 200 --reading-time-file data/reading_times.pkl)

# fusion (alpha=.5), 26 frontal electrodes dropped
run FUS_GLOBAL_FR26 --word-prior-alpha 0.5 --channel-keep "$KEEP26" &
run FUS_DUR_FR26   --word-prior-alpha 0.5 --channel-keep "$KEEP26" "${DUR[@]}" &
run A0_GLOBAL_FR26 --channel-keep "$KEEP26" &
wait
run A0_DUR_FR26    --channel-keep "$KEEP26" "${DUR[@]}" &
run FUS_FIX_FR26   --word-prior-alpha 0.5 --channel-keep "$KEEP26" --shuffle-mode fix &
run A0_FIX_FR26    --channel-keep "$KEEP26" --shuffle-mode fix &
wait
# milder frontopolar mask (16 electrodes), 89 retained
run FUS_GLOBAL_FR16 --word-prior-alpha 0.5 --channel-keep "$KEEP16" &
run FUS_DUR_FR16   --word-prior-alpha 0.5 --channel-keep "$KEEP16" "${DUR[@]}" &
run A0_GLOBAL_FR16 --channel-keep "$KEEP16" &
wait
run A0_DUR_FR16    --channel-keep "$KEEP16" "${DUR[@]}" &
wait
echo ALL_DONE
