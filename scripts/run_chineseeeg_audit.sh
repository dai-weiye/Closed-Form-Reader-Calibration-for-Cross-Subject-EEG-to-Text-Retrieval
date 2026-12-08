#!/bin/zsh
# ChineseEEG pipeline: download -> word features (band power, frozen CBraMod)
# -> paired-donor audits. Runs on any machine with mne, braindecode, torch;
# the CBraMod step uses a GPU when available.
set -e
cd "$(dirname "$0")/.."

SUBJECTS=${SUBJECTS:-"sub-04 sub-05 sub-06 sub-07 sub-08 sub-10 sub-13 sub-14 sub-15"}
RUNS=${RUNS:-"1,2,3"}
PY=${PYTHON_CHINESEEEG:-python3}

python scripts/fetch_chineseeeg.py "$RUNS"

for sub in ${=SUBJECTS}; do
  "$PY" scripts/build_chineseeeg.py --subject "$sub" --runs "$RUNS" \
    --out "data/chineseeeg/features/feat_$sub.npz"
  "$PY" scripts/build_chineseeeg_cbramod.py --subject "$sub" --runs "$RUNS" \
    --out "data/chineseeeg/features_cbr/cbr_$sub.npz"
done

python scripts/eval_chineseeeg_cv.py \
  --glob "data/chineseeeg/features/feat_sub-*.npz"

python scripts/decode_chineseeeg.py \
  --feats data/chineseeeg/features/feat_sub-*.npz \
  --center-pred --out-dir results/chineseeeg_audit
python scripts/decode_chineseeeg.py \
  --feats data/chineseeeg/features/feat_sub-*.npz \
  --center-pred --feature-source diff --out-dir results/chineseeeg_audit_d
python scripts/decode_chineseeeg.py \
  --feats data/chineseeeg/features_cbr/cbr_sub-*.npz \
  --center-pred --out-dir results/chineseeeg_audit_cbr

python scripts/decode_chineseeeg_sem.py \
  --feats data/chineseeeg/features/feat_sub-*.npz \
  --out-dir results/chineseeeg_sem
python scripts/decode_chineseeeg_sem.py \
  --feats data/chineseeeg/features_cbr/cbr_sub-*.npz \
  --out-dir results/chineseeeg_sem_cbr

echo CHINESEEEG_AUDIT_DONE
