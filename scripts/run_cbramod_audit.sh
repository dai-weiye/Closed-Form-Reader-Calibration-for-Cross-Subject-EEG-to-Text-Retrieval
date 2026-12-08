#!/bin/zsh
# Paired-donor audit with the frozen external CBraMod encoder, plus the
# internal band-power ridge under the identical decoder setting.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON_CBRAMOD:-python3}

FOLDS=${FOLDS:-"0 1 2 3 4 5"}
TAGS=${TAGS:-"CBR_GLOBAL CBR_LEN CBR_DUR RIDGE_GLOBAL RIDGE_LEN RIDGE_DUR"}
OUT=results/cbramod_audit
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/cache"

BASE=(--config configs/anchor_recipe.yaml --split test --pool all --beta 1
      --word-map support --test-support all --subj-norm --len-source eeg
      --len-scale 1.0 --order-window 1 --decode f1 --f1-tau 0.05
      --gamma 0.2 --order-weight 0.3 --f1-lambda 0.6)

run_tag() {
  local tag=$1
  for f in ${=FOLDS}; do
    local extra=()
    if [[ "$tag" == CBR_* ]]; then
      extra=(--word-emb-cache "$OUT/cache/fold$f.npz")
    fi
    local sm=()
    case "$tag" in
      *_LEN) sm=(--shuffle-mode length) ;;
      *_DUR) sm=(--shuffle-mode duration --duration-bin 200
                 --reading-time-file data/reading_times.pkl) ;;
    esac
    python3 scripts/wbag_decode.py "${BASE[@]}" "${extra[@]}" "${sm[@]}" \
      --folds "$f" --out-tag "_$tag" > "$LOGS/${tag}_fold${f}.log" 2>&1
    mkdir -p "$OUT/$tag"
    cp outputs/anchor_recipe/fold$f/*_${tag}.json "$OUT/$tag/fold$f.json"
    echo "done $tag fold$f"
  done
}

for f in ${=FOLDS}; do
  "$PY" scripts/dump_cbramod_word_embeddings.py \
    --fold "$f" --out "$OUT/cache/fold$f.npz" \
    > "$LOGS/dump_fold${f}.log" 2>&1
  echo "dumped cache fold$f"
done

for tag in ${=TAGS}; do
  run_tag "$tag"
done
echo CBRAMOD_AUDIT_DONE
