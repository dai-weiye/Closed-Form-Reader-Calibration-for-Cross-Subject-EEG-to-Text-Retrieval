# Results

- `tables/`: paper tables as CSV, from T1 (main results) through T32
  (paired-control AUCs).
- `json/`: aggregate metrics and significance tests.
- `per_fold/`: final per-row predictions for all six ZuCo 1.0 folds. Each JSON
  contains real and length-shuffled conditions, with references, predictions,
  subject IDs, and per-row semantic cosines. These are sufficient to rerun the
  paired tests without raw EEG.

Large intermediate dumps and model checkpoints are not included.

Key tables:

| File | Contents |
|---|---|
| `tables/T1_main_results.csv` | Same-bank baselines and WLE-CRD |
| `tables/T2_controls.csv` | Random, mode, length, shuffle, wrong-subject |
| `tables/T3_ablations.csv` | Six-fold component ablations |
| `tables/T5_calibration_kcurve.csv` | Calibration-budget curve |
| `tables/T20_truek.csv` | Whole-session calibration budgets |
| `tables/T22_external_bank.csv` | 700-candidate external bank |
| `tables/T24_overlap.csv` | Paired gap by calibration-bank lexical overlap |
| `tables/T25_pairing_auc.csv` | AUC / 4-way across calibration states |
| `tables/T26_test_time_adaptation.csv` | SATTC/EA/CORAL baselines |
| `tables/T27_external_bank_2k.csv` | 2,426-candidate external bank |
| `tables/T28_learned_baselines.csv` | Reader MLP, sequence, BPR-style baselines |
| `tables/T29_calibration_selection.csv` | Random vs active calibration |
| `tables/T30_random_bank.csv` | Real vs random unigram/length bank |
| `tables/T31_paired_inference.csv` | Subject-bootstrap and paired deltas |
| `tables/T32_control_auc.csv` | Wrong-reader/state and control AUCs |
| `json/calibration_overlap.json` | Quartile and contrast analysis |
| `per_fold/fold*_final_full_lenshuf.json` | Final real and shuffled test rows |
