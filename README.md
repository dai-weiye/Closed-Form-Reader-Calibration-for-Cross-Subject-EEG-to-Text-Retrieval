# Closed-Form Reader Calibration for Cross-Subject EEG-to-Text Retrieval

Code and experiment artifacts for **WLE-CRD**, a closed-form reader-state
calibration method for subject- and text-disjoint EEG-to-text retrieval on
ZuCo. The decoder estimates a reader state (feature normalization, a
reader-specific ridge map from EEG words to frozen MiniLM embeddings, and a
linear length law) from labelled calibration trials, then ranks a fixed bank
of training sentences. It uses no gradient training and no gates.

The task is **constrained selection from a fixed bank**, not open-vocabulary
generation. Absolute BLEU/ROUGE in this setting are prior-dominated, so the
paper's primary endpoint is paired discrimination: a true EEG--sentence pair
against donor pairs from the same reader.

## Main results

Six subject- and text-disjoint ZuCo 1.0 folds, 1,329 test rows, 12 readers.
Scores are corpus means over folds. The bank is 425--427 distinct training
sentences; full calibration uses about 425 paired trials (about 170 distinct
sentences).

| Method | B-1 | B-2 | B-3 | B-4 | R-1F |
|---|---:|---:|---:|---:|---:|
| Random sentence | 16.32 | 3.66 | 1.08 | 0.43 | 10.72 |
| Most frequent sentence | 15.61 | 4.82 | 1.60 | 0.64 | 10.70 |
| Length-only prior (restricted) | 18.10 | 5.27 | 1.60 | 0.62 | 13.34 |
| Same-shortlist length prior | 18.71 | 5.19 | 1.27 | 0.38 | **17.72** |
| Fully shared ridge | 17.66 | 4.43 | 1.43 | 0.58 | 13.01 |
| WLE-CRD, 100-sentence map | 20.13 | 5.35 | 1.67 | 0.63 | 15.11 |
| WLE-CRD, full calibration | **20.62** | **5.84** | **2.10** | **0.93** | 15.97 |
| Oracle text (ceiling) | 25.83 | 12.05 | 7.22 | 5.08 | 22.38 |

Paired endpoint (real EEG minus donor/shuffled EEG; AUC and 4-way forced
choice against three donors, chance 25%):

| Calibration | AUC | 4-way | Readers | R-1F | Delta R-1F |
|---|---:|---:|---:|---:|---:|
| Fully shared | 0.496 | 25.1 | --- | 13.01 | -0.01 |
| K=0 (shared map, reader normalization) | 0.507 | 26.4 | 8/12 | 12.69 | +0.68 |
| K=10 | 0.536 | 29.1 | 10/12 | 13.49 | +1.16 |
| K=50 | 0.556 | 31.4 | 11/12 | 14.70 | +1.12 |
| K=100 | 0.553 | 31.2 | 11/12 | 15.11 | +1.94 |
| Full pool | **0.584** | **34.6** | **12/12** | **15.97** | +2.59 |
| Support-disjoint bank | 0.583 | 34.9 | 12/12 | 15.34 | +2.17 |
| ZuCo 2.0: map + normalization | 0.520 | 27.0 | 11/18 | 12.85 | +0.25 |
| ZuCo 2.0: full recipe | **0.541** | **28.7** | **17/18** | **13.59** | **+0.98** |

ZuCo 2.0 full-recipe lexical gain is +0.98 R-1F (subject bootstrap
p = 0.0034). A 2,426-sentence external bank gives 0.589 AUC / 35.4% four-way;
a 2,000-sentence random unigram/length bank gives 0.537 / 28.2%, so part of the
absolute gain is bank-dependent while the real-bank advantage remains
(+0.047 AUC, +6.4 points).

## Repository layout

```
configs/                  final ZuCo 1.0 and ZuCo 2.0 configs
data/manifests/           six-fold subject- and text-disjoint splits (JSON)
data/ext_brown2k.txt      2,000-sentence external inventory (Brown corpus)
data/scrambled_bank2k.txt 2,000-sentence random unigram/length control bank
scripts/                  data preparation, decoder, evaluation, analyses
src/                      data loading, split construction, metrics, embeddings
results/tables/           paper tables T1--T32 as CSV
results/json/             aggregate result and significance dumps
results/per_fold/         final per-row real and length-shuffled predictions
tests/                    split and leakage unit tests
```

No raw EEG recordings are redistributed. ZuCo 1.0 and ZuCo 2.0 are public
under their original OSF licenses and must be downloaded separately.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Preprocessing follows the public EEG-To-Text codebase. Clone it into
`third_party/`:

```bash
mkdir -p third_party
git clone https://github.com/NeuSpeech/EEG-To-Text third_party/EEG-To-Text
```

## Data

- ZuCo 1.0: <https://osf.io/q3zws/>
- ZuCo 2.0: <https://osf.io/2urht/>

Download and prepare the normal-reading and task-specific-reading files:

```bash
python scripts/download_zuco.py --task task2-NR --jobs 8
python scripts/download_zuco.py --task task3-TSR --jobs 8
python scripts/prepare_zuco.py --task task2-NR
python scripts/prepare_zuco.py --task task3-TSR
```

Prepared pickles are written under `data/zuco/`. The released fold manifests
can be used directly; to rebuild them:

```bash
python scripts/build_folds.py \
  --config configs/anchor_recipe.yaml \
  --n-test 2 --n-val 2 --max-support 100 --seed 312 \
  --out data/manifests/zuco-nr-tsr-folds.json
```

Each fold assigns a unique sentence to one reader and one split, then keeps a
recording only when both its actual reader and its assigned sentence belong to
that split. BSLR = TSLR = 0, and no test sentence enters the bank.

## Reproduce the main decoder

Run the full-calibration decoder on all six test folds:

```bash
for fold in 0 1 2 3 4 5; do
  python scripts/wbag_decode.py \
    --config configs/anchor_recipe.yaml --split test --folds "$fold" \
    --pool union --topm 50 --beta 1 --word-map support \
    --subj-norm --len-source eeg --len-scale 1.0 \
    --order-weight 0.1 --order-window 1 --gamma 0.2 \
    --out-tag _final
done
```

Useful variants:

```bash
# 100-sentence reader map
... --support-k 100 --support-sample rand --out-tag _k100

# reader normalization only (shared map, K=0)
... --support-k 0 --out-tag _k0

# length-matched donor control
... --shuffle-mode length --shuffle-bin 1 --out-tag _final_lenshuf

# remove the calibration sentences from the candidate bank
... --bank-exclude-support --out-tag _final_supdisjoint

# external 2,426-sentence inventory
... --extra-bank-file data/ext_brown2k.txt --out-tag _ext2k

# random unigram/length bank control
... --bank-file data/scrambled_bank2k.txt --out-tag _randombank

# active k-center calibration at 20 sentences
... --support-k 20 --support-sample kcenter --out-tag _active20
```

The fused decoder writes one JSON per fold containing both the real and
shuffled conditions, including per-row semantic cosines and subject IDs. Use
those dumps for the paired endpoint:

```bash
python scripts/pairing_eval.py \
  --glob "outputs/anchor_recipe/fold*/calib_decode_test_*_final.json" \
  --nway 4 --draws 200 --bootstrap 10000 \
  --out results/json/pairing_final.json
```

The script reports per-subject AUC and 4-way accuracy, subject-bootstrap
confidence intervals, and the sign count. To compare two budgets:

```bash
python scripts/pairing_eval.py \
  --glob "outputs/anchor_recipe/fold*/calib_decode_test_*_k100.json" \
  --baseline-glob "outputs/anchor_recipe/fold*/calib_decode_test_*_k0.json" \
  --out results/json/pairing_k100_vs_k0.json
```

BPR-style hard-negative baseline (same bank and paired endpoint):

```bash
for fold in 0 1 2 3 4 5; do
  python scripts/bpr_calib_probe.py \
    --config configs/anchor_recipe.yaml --fold "$fold" \
    --epochs 30 --out "outputs/bpr_probe/fold${fold}.json"
done
```

ZuCo 2.0 full-recipe replication:

```bash
python scripts/wbag_decode.py \
  --config configs/zuco2_wle.yaml --split test \
  --pool union --topm 50 --beta 1 --gamma 0.2 \
  --word-map support --subj-norm --len-source eeg --len-scale 1.0 \
  --order-weight 0.1 --order-window 1 --out-tag _finalrecipe
```

## Results files

`results/tables/` contains the paper tables T1--T32, including the main
results, controls, ablations, per-fold ranges, whole-session budgets, ZuCo 2.0,
external/random banks, learned baselines, calibration selection, and paired
inference. `results/json/` contains aggregate metrics and significance tests;
`results/per_fold/` contains final per-row predictions with real and
length-shuffled conditions. See `results/README.md` for the index.

## Scope

The decoder performs constrained selection from a fixed sentence bank; it
does not generate novel text. Absolute lexical scores are prior-dominated by
construction. The primary evidence is the paired real-minus-donor endpoint,
with a length-matched control, a support-disjoint bank, a wrong-reader map, a
random-bank control, and a ZuCo 2.0 replication. The random-bank control shows
that part of the absolute gain is bank-dependent; the real-bank advantage over
that control is +0.047 AUC / +6.4 points four-way.

## Citation

```bibtex
@inproceedings{dai2027reader,
  title     = {Closed-Form Reader Calibration for Cross-Subject EEG-to-Text Retrieval},
  author    = {Dai, Weiye},
  booktitle = {ACL ARR},
  year      = {2027}
}
```

## License

Code is released under the MIT License. ZuCo 1.0 and ZuCo 2.0 remain under
their original dataset licenses; this repository includes only split manifests
and derived sentence inventories. See `NOTICE` for attribution.
