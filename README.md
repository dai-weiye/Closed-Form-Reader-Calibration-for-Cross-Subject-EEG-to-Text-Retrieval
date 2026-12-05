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
| Same-shortlist length prior | 18.71 | 5.19 | 1.27 | 0.38 | **17.72** |
| Fully shared ridge | 17.66 | 4.43 | 1.43 | 0.58 | 13.01 |
| WLE-CRD, 100-sentence map | 20.13 | 5.35 | 1.67 | 0.63 | 15.11 |
| WLE-CRD semantic, full calibration | **20.62** | **5.84** | **2.10** | **0.93** | 15.97 |
| Fusion, frequency/length shortlist | 20.78 | 5.73 | 1.84 | 0.71 | 18.41 |
| Union-pool fusion (main) | 19.81 | 5.51 | 1.74 | 0.72 | **19.35** |

The same-shortlist prior ignores EEG and emits one sentence per reader. The
union-pool fusion beats it on all five metrics; the semantic row keeps higher
B-1--B-4. The fusion uses `alpha 0.5`, `beta 0.85`, `omega 0.3`, `lambda 0.6`.

The primary evidence is the paired real-minus-shuffled gap, not the absolute
score: the fusion's global-shuffle gap is **+2.48 R-1F** with paired AUC
0.584 (12/12 readers), and its length-matched gap is **+1.22**. Without the
support prior (`alpha=0`) the fusion reaches AUC 0.584, matching the semantic
decoder, at 16.45 R-1F. The union pool raises R-1F to 19.35. Absolute R-1F
on this closed-set task is prior-dominated; the paper reports the paired gap,
a restricted length-only prior, a same-shortlist no-EEG prior, and a
calibration/bank lexical-overlap analysis.

Two independent six-fold reproduction manifests (`data/manifests/split777.json`
and `split2027.json`; no shared readers or test sentences with the reported
split) give 19.20 and 19.24 R-1F and AUC 0.584 and 0.627, beating the matched
no-EEG prior in all 12 folds. Aggregation: `scripts/split_replication.py`;
dumps: `results/replication/`; summary: `results/tables/T34_split_replication.csv`.

## Repository layout

```
configs/            final ZuCo 1.0 and ZuCo 2.0 configs
data/manifests/     six-fold subject- and text-disjoint splits (JSON)
data/zuco2_sentences.txt   unique ZuCo 2.0 sentences used for the external bank
scripts/            data preparation, decoder, evaluation, and analyses
src/                data loading, split construction, metrics, text embeddings
results/tables/     paper result tables as CSV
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
    --pool union --topm 50 --beta 0.85 \
    --word-map support --test-support all \
    --subj-norm --len-source eeg --len-scale 1.0 \
    --order-weight 0.3 --order-window 1 --gamma 0.2 \
    --decode f1 --f1-tau 0.05 --f1-lambda 0.6 \
    --word-prior-alpha 0.5 --out-tag "_fusion"
done
```

Add `--shuffle-mode length` for the length-matched donor control. For the
ZuCo 2.0 replication use `configs/zuco2_wle.yaml` and the dumps under
`results/dumps/zuco2/`. The significance script reads the real and shuffled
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

- `results/tables/T1_main_results.csv` through `T30_random_bank.csv`:
  paper tables, including the main results, controls, ablations, per-fold
  ranges, whole-session budgets, ZuCo 2.0, and the external bank.
- `results/json/`: aggregate metrics and subject-level significance tests.
- `results/per_fold/`: final per-row predictions for all six folds, with the
  real and length-shuffled conditions in the same JSON.

## Evaluation notes

The task is closed-set retrieval over about 425 training sentences. Test
references are never in the bank, so scores measure similarity to the nearest
bank sentence rather than open-vocabulary generation. Absolute lexical scores
in this setting are strongly influenced by sentence length and bank priors.
The paper therefore reports a paired real-minus-shuffled gap, a length-matched
donor control, a restricted length-only prior, and a same-shortlist no-EEG
prior. Results on ZuCo 2.0 replicate the full recipe with a positive lexical and
semantic endpoint (+0.98 R-1F, p=0.0034).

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
