# Closed-Form Reader Calibration for Cross-Subject EEG-to-Text Retrieval

Code and experiment artifacts for **WLE-CRD**, a closed-form reader-state
calibration method for subject- and text-disjoint EEG-to-text decoding.

The decoder maps word-level EEG band power to frozen MiniLM word embeddings
with a shared ridge map, adapts that map and the feature normalization to a
new reader from labelled calibration trials, and ranks a bank of training
sentences with word-bag evidence, a local order term, and an EEG-derived
length prior. It uses no gradient training and no gates. See the paper for the
full method and protocol.

## Main results

Six subject- and text-disjoint ZuCo 1.0 folds, 1,329 test rows, 12 readers.
Scores are corpus means over folds.

| Method | B-1 | B-2 | B-3 | B-4 | R-1F |
|---|---:|---:|---:|---:|---:|
| Length-only prior (restricted) | 18.10 | 5.27 | 1.60 | 0.62 | 13.34 |
| Length prior (no EEG) | 18.71 | 5.19 | 1.27 | 0.38 | 17.72 |
| Support-unigram text prior | 15.17 | 3.48 | 0.89 | 0.38 | **19.17** |
| Shared ridge (K=0) | 18.09 | 4.23 | 1.24 | 0.46 | 12.65 |
| WLE-CRD, 100-sentence map | 19.41 | 5.05 | 1.61 | 0.73 | 15.23 |
| WLE-CRD semantic, full map | **20.62** | **5.88** | **2.05** | **0.90** | 16.05 |
| Trial-only fusion (alpha=0) | 19.43 | 5.45 | 1.87 | 0.82 | 16.55 |
| Calibrated fusion (main) | 19.91 | 5.52 | 1.72 | 0.71 | **19.33** |

Both priors ignore EEG. The length prior emits one sentence per reader; the
support-unigram prior scores candidates by soft expected F1 under the
reader's support unigram. The calibrated fusion scores all 425--427 bank
sentences and reaches 19.33 R-1F and 19.91 B-1: +1.61 R-1F over the length
prior, but only +0.16 R-1F over the stronger support-unigram prior, with
+4.7 B-1. The fusion uses `alpha 0.5`, `beta 0.85`, `omega 0.3`,
`lambda 0.6` and reaches paired AUC 0.593 and four-way 35.3\% (12/12).

The primary evidence is the paired real-minus-shuffled gap, not the absolute
score: the fusion's global-shuffle gap is **+2.64 R-1F** with paired AUC
0.593 (12/12 readers); the length- and fixation-matched gaps are +1.31 and
+1.30, and matching total reading time (200-ms bins) leaves **+0.97** with
AUC 0.534 (9/12; +0.88 at 500-ms bins). Without the support prior
(`alpha=0`) the fusion reaches AUC 0.613 and four-way 39.1\% at 16.55 R-1F;
its gaps are **+1.56** (fixation-matched) and **+1.01** (reading-time-
matched, 200 ms), with AUC 0.584 and 0.553 and all 12 readers above 0.5,
beating both text priors on B-1--B-4. Dropping the 26 most anterior
electrodes (79 posterior channels) leaves the fusion's reading-time-matched
gap at **+1.10** (AUC 0.573, 12/12) and raises the EEG-only gap to
**+1.63** (AUC 0.585, 12/12; 6/6), so anterior ocular channels do not carry
the effect; `results/artifact_controls/summary.csv`. Absolute R-1F on this
closed-set task is prior-dominated; `results/tables/T36_prior_audit.csv`
lists six text-only predictors, and the frequency tie-break alone moves the
length prior from 17.72 to 12.07. Outside the bank, word-level retrieval
reaches W@10 10.0\% over 2,662--2,769 word types (chance 0.04\%, shuffled 7.8\%; a +2.2-point gap in all six folds;
`T37_word_open.csv`).

Two independent six-fold reproduction manifests (`data/manifests/split777.json`
and `split2027.json`; no shared readers or test sentences with the reported
split) give 19.11 and 19.23 R-1F and AUC 0.583 and 0.624, beating the matched
no-EEG prior in all 12 folds. Dumps: `results/final_fullbank/split777/` and
`split2027/`; summary: `results/tables/T34_split_replication.csv`.

## Repository layout

```
configs/            final ZuCo 1.0 and ZuCo 2.0 configs
data/manifests/     six-fold subject- and text-disjoint splits (JSON)
data/zuco2_sentences.txt   unique ZuCo 2.0 sentences used for the external bank
data/zuco_channel_masks.json  ZuCo row -> EGI electrode map; frontal masks
scripts/            data preparation, decoder, evaluation, and analyses
src/                data loading, split construction, metrics, text embeddings
results/tables/     paper result tables as CSV
results/artifact_controls/  frontal-electrode control dumps and summary.csv
results/weight_sweep/  one-at-a-time stream-weight sensitivity dumps
results/json/       aggregate result and significance dumps
results/per_fold/   final per-row real and length-shuffled test predictions
results/replication/  dumps for the two independent six-fold manifests
tests/              split and leakage unit tests
```

No raw EEG recordings are included. ZuCo 1.0 and ZuCo 2.0 are public under
their original licenses and must be downloaded from OSF.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The preprocessing path follows the public EEG-To-Text codebase. Clone it into
`third_party/`:

```bash
mkdir -p third_party
git clone https://github.com/NeuSpeech/EEG-To-Text third_party/EEG-To-Text
```

## Data

- ZuCo 1.0: <https://osf.io/q3zws/>
- ZuCo 2.0: <https://osf.io/2urht/>

Download the normal-reading (NR) and task-specific-reading (TSR) Matlab files:

```bash
python scripts/download_zuco.py --task task2-NR --jobs 8
python scripts/download_zuco.py --task task3-TSR --jobs 8
python scripts/prepare_zuco.py --task task2-NR
python scripts/prepare_zuco.py --task task3-TSR
```

The prepared pickles are written to `data/zuco/`. The fold manifest already in
this repository can be used directly; to rebuild it:

```bash
python scripts/build_folds.py \
  --config configs/anchor_recipe.yaml \
  --n-test 2 --n-val 2 --max-support 100 --seed 312 \
  --out data/manifests/zuco-nr-tsr-folds.json
```

The split assigns each unique sentence to one reader and one split, then keeps
a recording only when both its reader and sentence belong to that split, so
BSLR = TSLR = 0. No test sentence enters the candidate bank.

## Reproduce the decoder

First dump the per-fold sentence-level cosine rows used as the semantic stream:

```bash
for fold in 0 1 2 3 4 5; do
  python scripts/calib_decode.py \
    --config configs/anchor_recipe.yaml \
    --fold "$fold" --split test --topm 100 \
    --out "outputs/anchor_recipe/fold${fold}/calib_decode_test_topm100_dump.json"
done
```

The sentence-stream dumps used for the paper are also included under
`results/dumps/`; copy `results/dumps/zuco1/fold${fold}_test.json` to
`outputs/anchor_recipe/fold${fold}/calib_decode_test_topm100_dump.json`
before decoding.

Then run the calibrated fusion and its length-matched shuffle:

```bash
for fold in 0 1 2 3 4 5; do
  python scripts/wbag_decode.py \
    --config configs/anchor_recipe.yaml \
    --split test --folds "$fold" \
    --pool all --beta 0.85 \
    --word-map support --test-support all \
    --subj-norm --len-source eeg --len-scale 1.0 \
    --order-weight 0.3 --order-window 1 --gamma 0.2 \
    --decode f1 --f1-tau 0.05 --f1-lambda 0.6 \
    --word-prior-alpha 0.5 --out-tag "_fusion"
done
```

Add `--shuffle-mode length` for the length-matched donor control. Pass
`--shuffle-mode duration --duration-bin 200 --reading-time-file
data/reading_times.pkl` for the reading-time-matched control
(the pickle maps readers to sentence total reading times). For the
frontal-electrode control, pass the complement of `frontal26` from
`data/zuco_channel_masks.json` as `--channel-keep`; its six-fold dumps and
summary are in `results/artifact_controls/`, and
`python scripts/analyze_artifact_controls.py` regenerates `summary.csv`.
`data/reading_times.pkl` maps each reader to sentence total reading times
and is regenerated from the raw ZuCo mats with `scripts/extract_trt_mat5.py`. For the
ZuCo 2.0 replication use `configs/zuco2_wle.yaml` and the dumps under
`results/final_fullbank/zuco2/`. The significance script reads the real and shuffled
dumps:

```bash
python scripts/calib_significance.py \
  --split test --suffix "_fusion" \
  --glob "outputs/anchor_recipe/fold*/calib_decode_{split}{suffix}.json" \
  --out results/json/significance_fusion.json
```

The calibration/bank overlap analysis can be rerun from the released per-fold
dumps:

```bash
python scripts/calibration_overlap_analysis.py \
  --config configs/anchor_recipe.yaml \
  --dump-glob "results/per_fold/fold*_final_full_lenshuf.json" \
  --out results/json/calibration_overlap.json
```

## Results files

- `results/tables/T1_main_results.csv` through `T34_split_replication.csv`:
  paper tables. T1--T3, T5, T7, T12, T19, T25, T27 and T31--T35 are regenerated
  from the final full-bank dumps; remaining files document earlier protocols.
- `results/final_fullbank/`: six-fold test dumps behind the full-bank paper
  tables (ZuCo 1.0, ZuCo 2.0, and the two replication manifests).
- `scripts/refresh_fullbank_tables.py`: regenerates the final CSVs from those
  dumps.
- `data/reading_times.pkl` and `scripts/extract_trt_mat5.py`: per-sentence
  reading times for the strictest donor control, extracted from the raw ZuCo
  mats (NR/TSR) by a streaming MAT v5 reader.
- `results/artifact_controls/`: frontal-electrode ablation dumps and
  `summary.csv` (26- and 16-electrode masks; posterior-only decoding).
- `results/weight_sweep/`: one-at-a-time stream-weight sensitivity dumps.
- `data/zuco_channel_masks.json`: ZuCo row to EGI electrode mapping,
  coordinates, and the two frontal masks.
- `results/json/`: aggregate metrics and subject-level significance tests.
- `results/per_fold/`: final per-row predictions for all six folds, with the
  real and length-shuffled conditions in the same JSON.

## Evaluation notes

The task is closed-set retrieval over about 425 training sentences. Test
references are never in the bank, so scores measure similarity to the nearest
bank sentence rather than open-vocabulary generation. Absolute lexical scores
in this setting are strongly influenced by sentence length and bank priors.
The paper therefore reports a paired real-minus-shuffled gap, length-, fixation- and
reading-time-matched donor controls, a frontal-electrode ablation, a restricted
length-only prior, and a same-shortlist no-EEG
prior. Results on ZuCo 2.0 replicate the full-bank fusion with a positive
lexical endpoint (+2.45 R-1F over the semantic decoder, p=0.031) and a small
AUC gain (+0.017, p=0.47).
Six-fold sign-flip tests have a minimum attainable p of 0.031; the paper
reports them descriptively and bases inference on reader-level sign tests,
bootstrap intervals, and the independent split and corpus replications.

## Citation

```bibtex
@inproceedings{calibration-eeg2text-2027,
  title     = {Closed-Form Reader Calibration for Cross-Subject EEG-to-Text Retrieval},
  author    = {Anonymous},
  booktitle = {ACL ARR},
  year      = {2027}
}
```

Update the author list and venue when the paper is public.

## License

Code is released under the MIT License. ZuCo 1.0 and ZuCo 2.0 remain under
their original dataset licenses; this repository includes only split manifests
and derived sentence inventories.

The calibrated fusion (alpha 0.5, beta 0.85, omega 0.3, lambda 0.6) is
reported in T33, T25 and T31 and the `fusion`, `fusion_disjoint`,
`fusion_lenshuf`, `fusion_seeds`, `fusion_alpha`, `fusion_val` and
`zuco2_fusion` per-fold subdirectories. The semantic decoder, K-budget
controls and earlier expected-F1 variants remain in their respective
subdirectories.
