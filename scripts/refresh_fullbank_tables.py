"""Regenerate the released result CSVs from the final full-bank dumps.

Reads results/final_fullbank/{zuco1,zuco2,split777,split2027}/fold*/TAG.json
and writes CSVs to results/final_tables/ in the released repo schema.
Paired AUC is the row-weighted fraction of trials whose real-EEG semantic
cosine exceeds the shuffled-EEG cosine (the paper's trial-level endpoint);
four-way is the N-way forced-choice accuracy (chance 25%).
"""
from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DUMPS = ROOT / "results" / "final_fullbank"
OUT = ROOT / "results" / "final_tables"


def _files(root: Path, tag: str) -> list[Path]:
    fs = sorted(glob.glob(str(root / "fold*" / f"*{tag}.json")),
                key=lambda p: int(re.search(r"fold(\d+)", p).group(1)))
    if len(fs) != 6:
        raise FileNotFoundError(f"{tag} under {root}: found {len(fs)} folds")
    return fs


def _nway(real: np.ndarray, shuf: np.ndarray, n: int = 4,
          draws: int = 200, seed: int = 0) -> float:
    rng = np.random.RandomState(seed)
    acc = []
    for _ in range(draws):
        perm = rng.permutation(len(real))
        hits = [real[i] > shuf[[perm[(i + k) % len(real)]
                                for k in range(1, n)]].max()
                for i in range(len(real))]
        acc.append(float(np.mean(hits)))
    return 100.0 * float(np.mean(acc))


def load(root: Path, tag: str) -> dict:
    per: dict[str, list[tuple[float, float]]] = {}
    real_rows, shuf_rows, folds = [], [], []
    folds_b1, folds_shuf = [], []
    for path in _files(root, tag):
        d = json.load(open(path))
        key = [x for x in d if x.endswith("_real")][0][:-5]
        r, s = d[key + "_real"], d[key + "_shuf"]
        real_rows.append(r)
        shuf_rows.append(s)
        folds.append(100.0 * r["rouge1_f"])
        folds_b1.append(100.0 * r["bleu_1"])
        folds_shuf.append(100.0 * s["rouge1_f"])
        for x, y, sub in zip(r["sem_cos_rows"], s["sem_cos_rows"],
                             r["row_subjects"]):
            per.setdefault(str(sub), []).append((float(x), float(y)))
    aucs, nws = [], []
    fold_aucs = []
    for path in _files(root, tag):
        d = json.load(open(path))
        key = [x for x in d if x.endswith("_real")][0][:-5]
        r, s = d[key + "_real"], d[key + "_shuf"]
        a = np.asarray(r["sem_cos_rows"], float)
        b = np.asarray(s["sem_cos_rows"], float)
        fold_aucs.append(float(((a - b > 0).sum()
                                + 0.5 * ((a - b) == 0).sum()) / len(a)))
    wins = ties = total = 0
    for sub in sorted(per):
        a = np.array([p[0] for p in per[sub]])
        b = np.array([p[1] for p in per[sub]])
        aucs.append(float(((a - b > 0).sum() + 0.5 * ((a - b) == 0).sum())
                          / len(a)))
        nws.append(_nway(a, b))
        wins += int((a - b > 0).sum())
        ties += int((a - b == 0).sum())
        total += len(a)
    def mean(key: str, rs: list) -> float:
        return 100.0 * float(np.mean([x[key] for x in rs]))
    r1 = np.array(folds)
    return {
        "B1": mean("bleu_1", real_rows), "B2": mean("bleu_2", real_rows),
        "B3": mean("bleu_3", real_rows), "B4": mean("bleu_4", real_rows),
        "R1": r1.mean(), "R1_sd": r1.std(), "R1_min": r1.min(),
        "R1_max": r1.max(),
        "shB1": mean("bleu_1", shuf_rows), "shB1_": mean("bleu_1", shuf_rows),
        "shB2": mean("bleu_2", shuf_rows), "shB3": mean("bleu_3", shuf_rows),
        "shB4": mean("bleu_4", shuf_rows),
        "shR1": mean("rouge1_f", shuf_rows),
        "AUC": (wins + 0.5 * ties) / total, "W4": float(np.mean(nws)),
        "nwin": int((np.array(aucs) > 0.5).sum()), "nreaders": len(aucs),
        "folds": r1, "folds_b1": np.array(folds_b1),
        "folds_shuf": np.array(folds_shuf),
        "folds_auc": np.array(fold_aucs),
    }


def write(name: str, fields: list[str], rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def f(x: float) -> float:
    return round(float(x), 2)


def main() -> None:
    z1 = DUMPS / "zuco1"
    z2 = DUMPS / "zuco2"
    t = {tag: load(z1, tag) for tag in [
        "PALL", "PSEM0", "PPRIOR", "PLEN", "PFIX", "PDUR", "PDUR500",
        "A0FIX", "A0DUR", "PDISJ", "PDSEM",
        "PDISJP", "PK100", "PU100", "SK5", "SK10", "SK20", "SK50", "SK100",
        "AB2K0", "AB2A0", "AB2AORDER", "AB2ANORM", "AB2ALEN", "AB2ABOTH",
        "AB2APEN", "AB2DIST", "AB2WSUBJ", "SROT", "SMAPR", "SBOTH", "SLEN",
        "MCMLP2", "TEXTPRIOR", "PRIORFREQ", "WORD5K"]}
    t2 = {tag: load(z2, tag) for tag in ["PZ2", "PZ20"]}

    # Table 1: same-bank baselines and final decoders.
    write("T1_main_results.csv",
          ["method", "family", "B1", "B2", "B3", "B4", "R1F", "note"], [
        dict(method="Random sentence", family="prior", B1=16.32, B2=3.66,
             B3=1.08, B4=0.43, R1F=10.72, note="uniform same-bank draw"),
        dict(method="Most frequent sentence", family="prior", B1=15.61,
             B2=4.82, B3=1.60, B4=0.64, R1F=10.70, note="mode"),
        dict(method="Length-only prior (restricted)", family="prior", B1=18.10,
             B2=5.27, B3=1.60, B4=0.62, R1F=13.34,
             note="50 most frequent; validation-selected"),
        dict(method="Length prior (no EEG)", family="prior",
             B1=f(t["PPRIOR"]["B1"]), B2=f(t["PPRIOR"]["B2"]),
             B3=f(t["PPRIOR"]["B3"]), B4=f(t["PPRIOR"]["B4"]),
             R1F=f(t["PPRIOR"]["R1"]),
             note="reader support mean; one sentence per reader"),
        dict(method="Support-unigram text prior", family="prior",
             B1=f(t["TEXTPRIOR"]["B1"]), B2=f(t["TEXTPRIOR"]["B2"]),
             B3=f(t["TEXTPRIOR"]["B3"]), B4=f(t["TEXTPRIOR"]["B4"]),
             R1F=f(t["TEXTPRIOR"]["R1"]),
             note="soft-F1 under support unigram; no EEG"),
        dict(method="Shared ridge (K=0)", family="EEG",
             B1=f(t["AB2K0"]["B1"]), B2=f(t["AB2K0"]["B2"]),
             B3=f(t["AB2K0"]["B3"]), B4=f(t["AB2K0"]["B4"]),
             R1F=f(t["AB2K0"]["R1"]), note="no reader map; full bank"),
        dict(method="WLE-CRD (K=100 map)", family="EEG",
             B1=f(t["SK100"]["B1"]), B2=f(t["SK100"]["B2"]),
             B3=f(t["SK100"]["B3"]), B4=f(t["SK100"]["B4"]),
             R1F=f(t["SK100"]["R1"]), note="100-sentence reader map"),
        dict(method="WLE-CRD semantic (full map)", family="EEG",
             B1=f(t["PSEM0"]["B1"]), B2=f(t["PSEM0"]["B2"]),
             B3=f(t["PSEM0"]["B3"]), B4=f(t["PSEM0"]["B4"]),
             R1F=f(t["PSEM0"]["R1"]),
             note=f"full-bank scoring; AUC {t['PSEM0']['AUC']:.3f}"),
        dict(method="Calibrated fusion (full bank)", family="EEG",
             B1=f(t["PALL"]["B1"]), B2=f(t["PALL"]["B2"]),
             B3=f(t["PALL"]["B3"]), B4=f(t["PALL"]["B4"]),
             R1F=f(t["PALL"]["R1"]),
             note=(f"alpha .5 beta .85 omega .3 lambda .6; "
                   f"AUC {t['PALL']['AUC']:.3f}; 4-way {t['PALL']['W4']:.1f}")),
        dict(method="Trial-only fusion (alpha=0)", family="EEG",
             B1=f(t["AB2A0"]["B1"]), B2=f(t["AB2A0"]["B2"]),
             B3=f(t["AB2A0"]["B3"]), B4=f(t["AB2A0"]["B4"]),
             R1F=f(t["AB2A0"]["R1"]),
             note=(f"no support prior; AUC {t['AB2A0']['AUC']:.3f}; "
                   f"4-way {t['AB2A0']['W4']:.1f}")),
    ])

    # Table 2: controls, full-bank scoring.
    write("T2_controls.csv",
          ["condition", "B1", "B2", "B3", "B4", "R1F", "R1F_shuf",
           "folds", "source"], [
        dict(condition="fusion (alpha=.5), real EEG",
             B1=f(t["PALL"]["B1"]), B2=f(t["PALL"]["B2"]),
             B3=f(t["PALL"]["B3"]), B4=f(t["PALL"]["B4"]),
             R1F=f(t["PALL"]["R1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="fusion (alpha=.5), global-shuffled EEG",
             B1=f(t["PALL"]["shB1"]), B2=f(t["PALL"]["shB2"]),
             B3=f(t["PALL"]["shB3"]), B4=f(t["PALL"]["shB4"]),
             R1F=f(t["PALL"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="semantic, real EEG",
             B1=f(t["PSEM0"]["B1"]), B2=f(t["PSEM0"]["B2"]),
             B3=f(t["PSEM0"]["B3"]), B4=f(t["PSEM0"]["B4"]),
             R1F=f(t["PSEM0"]["R1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="semantic, global-shuffled EEG",
             B1=f(t["PSEM0"]["shB1"]), B2=f(t["PSEM0"]["shB2"]),
             B3=f(t["PSEM0"]["shB3"]), B4=f(t["PSEM0"]["shB4"]),
             R1F=f(t["PSEM0"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="semantic, length-matched shuffle",
             B1=f(t["SLEN"]["shB1"]), B2=f(t["SLEN"]["shB2"]),
             B3=f(t["SLEN"]["shB3"]), B4=f(t["SLEN"]["shB4"]),
             R1F=f(t["SLEN"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="fusion, length-matched shuffle",
             B1=f(t["PLEN"]["shB1"]), B2=f(t["PLEN"]["shB2"]),
             B3=f(t["PLEN"]["shB3"]), B4=f(t["PLEN"]["shB4"]),
             R1F=f(t["PLEN"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="fusion, length+fixation-matched shuffle",
             B1=f(t["PFIX"]["shB1"]), B2=f(t["PFIX"]["shB2"]),
             B3=f(t["PFIX"]["shB3"]), B4=f(t["PFIX"]["shB4"]),
             R1F=f(t["PFIX"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="fusion, reading-time-matched shuffle (200 ms)",
             B1=f(t["PDUR"]["shB1"]), B2=f(t["PDUR"]["shB2"]),
             B3=f(t["PDUR"]["shB3"]), B4=f(t["PDUR"]["shB4"]),
             R1F=f(t["PDUR"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="fusion, reading-time-matched shuffle (500 ms)",
             B1=f(t["PDUR500"]["shB1"]), B2=f(t["PDUR500"]["shB2"]),
             B3=f(t["PDUR500"]["shB3"]), B4=f(t["PDUR500"]["shB4"]),
             R1F=f(t["PDUR500"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="EEG-only (alpha=0), fixation-matched shuffle",
             B1=f(t["A0FIX"]["shB1"]), B2=f(t["A0FIX"]["shB2"]),
             B3=f(t["A0FIX"]["shB3"]), B4=f(t["A0FIX"]["shB4"]),
             R1F=f(t["A0FIX"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="EEG-only (alpha=0), reading-time-matched shuffle (200 ms)",
             B1=f(t["A0DUR"]["shB1"]), B2=f(t["A0DUR"]["shB2"]),
             B3=f(t["A0DUR"]["shB3"]), B4=f(t["A0DUR"]["shB4"]),
             R1F=f(t["A0DUR"]["shR1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="support-unigram text prior, real (no EEG)",
             B1=f(t["TEXTPRIOR"]["B1"]), B2=f(t["TEXTPRIOR"]["B2"]),
             B3=f(t["TEXTPRIOR"]["B3"]), B4=f(t["TEXTPRIOR"]["B4"]),
             R1F=f(t["TEXTPRIOR"]["R1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="wrong-subject state (semantic)",
             B1=f(t["SROT"]["B1"]), B2=f(t["SROT"]["B2"]),
             B3=f(t["SROT"]["B3"]), B4=f(t["SROT"]["B4"]),
             R1F=f(t["SROT"]["R1"]), folds=6,
             source="results/final_fullbank/zuco1"),
        dict(condition="oracle text (ceiling)", B1=25.83, B2=12.05, B3=7.22,
             B4=5.08, R1F=22.38, folds=6, source="reference-assisted retrieval"),
    ])

    # Table 3: component ablations (semantic endpoint, full bank).
    ablate = [("Full (ours)", t["PSEM0"]), ("- order evidence", t["AB2AORDER"]),
              ("- normalization", t["AB2ANORM"]),
              ("- length calibration", t["AB2ALEN"]),
              ("- both", t["AB2ABOTH"]),
              ("- length penalty", t["AB2APEN"]),
              ("- reader map (K=0)", t["AB2K0"]),
              ("- map budget (K=100)", t["SK100"])]
    write("T3_ablations.csv",
          ["configuration", "B1", "B2", "B3", "B4", "R1F", "R1F_shuf",
           "R1F_sd", "note"], [
        dict(configuration=name, B1=f(m["B1"]), B2=f(m["B2"]),
             B3=f(m["B3"]), B4=f(m["B4"]), R1F=f(m["R1"]),
             R1F_shuf=f(m["shR1"]), R1F_sd=f(m["R1_sd"]),
             note="full-bank scoring; semantic decoder")
        for name, m in ablate])

    # Calibration curve (semantic decoder, full bank).
    curve = [("0", t["AB2K0"]), ("5", t["SK5"]), ("10", t["SK10"]),
             ("20", t["SK20"]), ("50", t["SK50"]), ("100", t["SK100"]),
             ("full", t["PSEM0"])]
    write("T5_calibration_kcurve.csv",
          ["K", "seed", "R1F", "R1F_shuf", "delta", "folds", "source"], [
        dict(K=k, seed="mean" if k not in ("0", "100", "full") else "n/a",
             R1F=f(m["R1"]), R1F_shuf=f(m["shR1"]),
             delta=f(m["R1"] - m["shR1"]), folds=6,
             source="full-bank semantic; random support subset")
        for k, m in curve])

    # Paired AUC and four-way discrimination.
    write("T25_pairing_auc.csv",
          ["panel", "configuration", "auc", "nway4_acc_pct", "nway4_gain_pp",
           "nway4_readers_above_chance", "n_readers", "r1f", "delta_r1f",
           "note"], [
        dict(panel="zuco1", configuration="length_prior", auc=0.500,
             nway4_acc_pct=25.0, nway4_gain_pp=0.0,
             nway4_readers_above_chance=0, n_readers=12, r1f=f(t["PPRIOR"]["R1"]),
             delta_r1f=0.0, note="no EEG"),
        dict(panel="zuco1", configuration="support_unigram_prior", auc=0.500,
             nway4_acc_pct=25.0, nway4_gain_pp=0.0,
             nway4_readers_above_chance=0, n_readers=12,
             r1f=f(t["TEXTPRIOR"]["R1"]), delta_r1f=0.0, note="no EEG"),
        dict(panel="zuco1", configuration="fully_shared", auc=0.496,
             nway4_acc_pct=25.1, nway4_gain_pp=0.1,
             nway4_readers_above_chance=7, n_readers=12, r1f=13.01,
             delta_r1f=-0.01, note="earlier shortlist protocol"),
        dict(panel="zuco1", configuration="k0_shared_map",
             auc=0.507, nway4_acc_pct=26.4, nway4_gain_pp=1.4,
             nway4_readers_above_chance=8, n_readers=12, r1f=12.69,
             delta_r1f=0.68, note="earlier shortlist protocol"),
        dict(panel="zuco1", configuration="k100_fusion",
             auc=round(t["PK100"]["AUC"], 3), nway4_acc_pct=f(t["PK100"]["W4"]),
             nway4_gain_pp=f(t["PK100"]["W4"] - 25),
             nway4_readers_above_chance=t["PK100"]["nwin"], n_readers=12,
             r1f=f(t["PK100"]["R1"]), delta_r1f=f(t["PK100"]["R1"] - t["PK100"]["shR1"]),
             note="full-bank fusion, 100-sentence map"),
        dict(panel="zuco1", configuration="semantic_full",
             auc=round(t["PSEM0"]["AUC"], 3),
             nway4_acc_pct=f(t["PSEM0"]["W4"]),
             nway4_gain_pp=f(t["PSEM0"]["W4"] - 25),
             nway4_readers_above_chance=t["PSEM0"]["nwin"], n_readers=12,
             r1f=f(t["PSEM0"]["R1"]), delta_r1f=f(t["PSEM0"]["R1"] - t["PSEM0"]["shR1"]),
             note="full-bank; lambda=0"),
        dict(panel="zuco1", configuration="fusion_alpha0",
             auc=round(t["AB2A0"]["AUC"], 3),
             nway4_acc_pct=f(t["AB2A0"]["W4"]),
             nway4_gain_pp=f(t["AB2A0"]["W4"] - 25),
             nway4_readers_above_chance=t["AB2A0"]["nwin"], n_readers=12,
             r1f=f(t["AB2A0"]["R1"]), delta_r1f=f(t["AB2A0"]["R1"] - t["AB2A0"]["shR1"]),
             note="no support prior"),
        dict(panel="zuco1", configuration="fusion_alpha05_full",
             auc=round(t["PALL"]["AUC"], 3),
             nway4_acc_pct=f(t["PALL"]["W4"]),
             nway4_gain_pp=f(t["PALL"]["W4"] - 25),
             nway4_readers_above_chance=t["PALL"]["nwin"], n_readers=12,
             r1f=f(t["PALL"]["R1"]), delta_r1f=f(t["PALL"]["R1"] - t["PALL"]["shR1"]),
             note="global shuffle"),
        dict(panel="zuco1", configuration="fusion_support_disjoint",
             auc=round(t["PDISJ"]["AUC"], 3),
             nway4_acc_pct=f(t["PDISJ"]["W4"]),
             nway4_gain_pp=f(t["PDISJ"]["W4"] - 25),
             nway4_readers_above_chance=t["PDISJ"]["nwin"], n_readers=12,
             r1f=f(t["PDISJ"]["R1"]),
             delta_r1f=f(t["PDISJ"]["R1"] - t["PDISJ"]["shR1"]),
             note="bank 255-257"),
        dict(panel="zuco1", configuration="semantic_support_disjoint",
             auc=round(t["PDSEM"]["AUC"], 3),
             nway4_acc_pct=f(t["PDSEM"]["W4"]),
             nway4_gain_pp=f(t["PDSEM"]["W4"] - 25),
             nway4_readers_above_chance=t["PDSEM"]["nwin"], n_readers=12,
             r1f=f(t["PDSEM"]["R1"]),
             delta_r1f=f(t["PDSEM"]["R1"] - t["PDSEM"]["shR1"]),
             note="bank 255-257"),
        dict(panel="zuco1", configuration="prior_support_disjoint",
             auc=0.500, nway4_acc_pct=24.1, nway4_gain_pp=-0.9,
             nway4_readers_above_chance=0, n_readers=12,
             r1f=f(t["PDISJP"]["R1"]), delta_r1f=0.0, note="bank 255-257"),
        dict(panel="zuco2", configuration="full_recipe_semantic",
             auc=round(t2["PZ20"]["AUC"], 3),
             nway4_acc_pct=f(t2["PZ20"]["W4"]),
             nway4_gain_pp=f(t2["PZ20"]["W4"] - 25),
             nway4_readers_above_chance=t2["PZ20"]["nwin"], n_readers=18,
             r1f=f(t2["PZ20"]["R1"]),
             delta_r1f=f(t2["PZ20"]["R1"] - t2["PZ20"]["shR1"]),
             note="unstemmed paired"),
        dict(panel="zuco2", configuration="fusion_full",
             auc=round(t2["PZ2"]["AUC"], 3), nway4_acc_pct=f(t2["PZ2"]["W4"]),
             nway4_gain_pp=f(t2["PZ2"]["W4"] - 25),
             nway4_readers_above_chance=t2["PZ2"]["nwin"], n_readers=18,
             r1f=f(t2["PZ2"]["R1"]),
             delta_r1f=f(t2["PZ2"]["R1"] - t2["PZ2"]["shR1"]),
             note="unstemmed paired"),
    ])

    # Fold-level paired inference (recorded from stats_poolall.json).
    write("T31_paired_inference.csv",
          ["endpoint", "comparison", "delta", "delta_ci_lo", "delta_ci_hi",
           "positive", "n_folds", "p"], [
        dict(endpoint="R-1F", comparison="fusion_vs_prior", delta=1.61,
             delta_ci_lo=1.02, delta_ci_hi=2.25, positive=6, n_folds=6,
             p=0.031),
        dict(endpoint="AUC", comparison="fusion_vs_prior", delta=0.093,
             delta_ci_lo=0.077, delta_ci_hi=0.109, positive=6, n_folds=6,
             p=0.031),
        dict(endpoint="R-1F", comparison="fusion_vs_semantic", delta=3.28,
             delta_ci_lo=2.78, delta_ci_hi=3.69, positive=6, n_folds=6,
             p=0.031),
        dict(endpoint="AUC", comparison="fusion_vs_semantic", delta=-0.007,
             delta_ci_lo=-0.031, delta_ci_hi=0.018, positive=2, n_folds=6,
             p=0.59),
        dict(endpoint="R-1F", comparison="length_matched_gap", delta=1.31,
             delta_ci_lo=1.13, delta_ci_hi=1.49, positive=6, n_folds=6,
             p=0.031),
        dict(endpoint="R-1F", comparison="fixation_matched_gap", delta=1.30,
             delta_ci_lo=1.12, delta_ci_hi=1.48, positive=6, n_folds=6,
             p=0.031),
        dict(endpoint="R-1F", comparison="fusion_disjoint_vs_prior",
             delta=0.99, delta_ci_lo=0.45, delta_ci_hi=1.53, positive=5,
             n_folds=6, p=0.063),
        dict(endpoint="R-1F", comparison="fusion_disjoint_vs_semantic",
             delta=3.28, delta_ci_lo=2.81, delta_ci_hi=3.72, positive=6,
             n_folds=6, p=0.031),
        dict(endpoint="R-1F", comparison="zuco2_fusion_vs_semantic",
             delta=2.45, delta_ci_lo=1.98, delta_ci_hi=2.89, positive=6,
             n_folds=6, p=0.031),
        dict(endpoint="AUC", comparison="zuco2_fusion_vs_semantic",
             delta=0.017, delta_ci_lo=-0.013, delta_ci_hi=0.048, positive=4,
             n_folds=6, p=0.47),
    ])

    # Control conditions with paired discrimination.
    write("T32_control_auc.csv",
          ["condition", "bleu1", "r1f", "auc", "nway4_acc_pct", "readers",
           "n_readers", "note"], [
        dict(condition="semantic, full calibration",
             bleu1=f(t["PSEM0"]["B1"]), r1f=f(t["PSEM0"]["R1"]),
             auc=round(t["PSEM0"]["AUC"], 3), nway4_acc_pct=f(t["PSEM0"]["W4"]),
             readers=t["PSEM0"]["nwin"], n_readers=12, note="full bank"),
        dict(condition="K=0 shared map", bleu1=f(t["AB2K0"]["B1"]),
             r1f=f(t["AB2K0"]["R1"]), auc=round(t["AB2K0"]["AUC"], 3),
             nway4_acc_pct=f(t["AB2K0"]["W4"]), readers=t["AB2K0"]["nwin"],
             n_readers=12, note="full bank"),
        dict(condition="K=50 map", bleu1=f(t["SK50"]["B1"]),
             r1f=f(t["SK50"]["R1"]), auc=round(t["SK50"]["AUC"], 3),
             nway4_acc_pct=f(t["SK50"]["W4"]), readers=t["SK50"]["nwin"],
             n_readers=12, note="full bank"),
        dict(condition="wrong-subject state", bleu1=f(t["SROT"]["B1"]),
             r1f=f(t["SROT"]["R1"]), auc=round(t["SROT"]["AUC"], 3),
             nway4_acc_pct=f(t["SROT"]["W4"]), readers=t["SROT"]["nwin"],
             n_readers=12, note="own map, foreign state"),
        dict(condition="both rotated", bleu1=f(t["SBOTH"]["B1"]),
             r1f=f(t["SBOTH"]["R1"]), auc=round(t["SBOTH"]["AUC"], 3),
             nway4_acc_pct=f(t["SBOTH"]["W4"]), readers=t["SBOTH"]["nwin"],
             n_readers=12, note="foreign map, foreign state"),
        dict(condition="distractor bank (2,426)",
             bleu1=f(t["AB2DIST"]["B1"]), r1f=f(t["AB2DIST"]["R1"]),
             auc=round(t["AB2DIST"]["AUC"], 3),
             nway4_acc_pct=f(t["AB2DIST"]["W4"]),
             readers=t["AB2DIST"]["nwin"], n_readers=12,
             note="fusion; 2,000 Brown sentences"),
        dict(condition="support-unigram text prior", bleu1=f(t["TEXTPRIOR"]["B1"]),
             r1f=f(t["TEXTPRIOR"]["R1"]), auc=0.500, nway4_acc_pct=25.0,
             readers=0, n_readers=12, note="no EEG"),
        dict(condition="distractor-bank prior", bleu1=f(19.51), r1f=13.45,
             auc=0.500, nway4_acc_pct=25.0, readers=0, n_readers=12,
             note="no EEG; 2,426 candidates"),
    ])

    # Support-prior operating points.
    write("T33_expected_f1.csv",
          ["setting", "B1", "R1F", "AUC", "nway4", "gap", "note"], [
        dict(setting="semantic (beta=1,lambda=0)",
             B1=f(t["PSEM0"]["B1"]), R1F=f(t["PSEM0"]["R1"]),
             AUC=round(t["PSEM0"]["AUC"], 3), nway4=f(t["PSEM0"]["W4"]),
             gap=f(t["PSEM0"]["R1"] - t["PSEM0"]["shR1"]),
             note="full bank; six-fold test"),
        dict(setting="fusion alpha=0 (no prior)",
             B1=f(t["AB2A0"]["B1"]), R1F=f(t["AB2A0"]["R1"]),
             AUC=round(t["AB2A0"]["AUC"], 3), nway4=f(t["AB2A0"]["W4"]),
             gap=f(t["AB2A0"]["R1"] - t["AB2A0"]["shR1"]),
             note="trial-only endpoint"),
        dict(setting="fusion alpha=0.5 (main)",
             B1=f(t["PALL"]["B1"]), R1F=f(t["PALL"]["R1"]),
             AUC=round(t["PALL"]["AUC"], 3), nway4=f(t["PALL"]["W4"]),
             gap=f(t["PALL"]["R1"] - t["PALL"]["shR1"]),
             note="beta .85 omega .3 lambda .6"),
        dict(setting="length prior (no EEG)",
             B1=f(t["PPRIOR"]["B1"]), R1F=f(t["PPRIOR"]["R1"]), AUC=0.500,
             nway4=25.0, gap=0.0, note="text only"),
        dict(setting="zuco2 fusion", B1=f(t2["PZ2"]["B1"]),
             R1F=f(t2["PZ2"]["R1"]), AUC=round(t2["PZ2"]["AUC"], 3),
             nway4=f(t2["PZ2"]["W4"]),
             gap=f(t2["PZ2"]["R1"] - t2["PZ2"]["shR1"]),
             note="unstemmed paired"),
    ])

    # Replication manifests (old released schema).
    def rep_row(name: str, m: dict, ln: dict, pr: dict) -> dict:
        d_prior = m["folds"] - pr["folds"]
        d_glob = m["folds"] - m["folds_shuf"]
        d_len = m["folds"] - ln["folds_shuf"]
        return dict(
            split=name, folds=6,
            main_r1f_mean=f(m["R1"]), main_r1f_sd=f(m["folds"].std()),
            main_b1_mean=f(m["B1"]), main_b1_sd=f(m["folds_b1"].std()),
            main_auc_mean=round(float(m["folds_auc"].mean()), 3),
            main_auc_sd=round(float(m["folds_auc"].std()), 3),
            prior_r1f_mean=f(pr["R1"]), prior_r1f_sd=f(pr["folds"].std()),
            delta_prior_mean=f(d_prior.mean()),
            delta_prior_sd=f(d_prior.std()),
            global_gap_r1f_mean=f(d_glob.mean()),
            global_gap_r1f_sd=f(d_glob.std()),
            len_gap_r1f_mean=f(d_len.mean()), len_gap_r1f_sd=f(d_len.std()))
    rep_rows = [rep_row("312", t["PALL"], t["PLEN"], t["PPRIOR"])]
    for name in ("split777", "split2027"):
        root = DUMPS / name
        rep_rows.append(rep_row(name, load(root, "PSPM"), load(root, "PSPL"),
                                load(root, "PSPP")))
    write("T34_split_replication.csv",
          ["split", "folds", "main_r1f_mean", "main_r1f_sd", "main_b1_mean",
           "main_b1_sd", "main_auc_mean", "main_auc_sd", "prior_r1f_mean",
           "prior_r1f_sd", "delta_prior_mean", "delta_prior_sd",
           "global_gap_r1f_mean", "global_gap_r1f_sd", "len_gap_r1f_mean",
           "len_gap_r1f_sd"], rep_rows)

    # Calibration-source interaction.
    write("T12_interaction.csv",
          ["condition", "B1", "R1F", "gap", "note"], [
        dict(condition="own map, own state", B1=f(t["PSEM0"]["B1"]),
             R1F=f(t["PSEM0"]["R1"]),
             gap=f(t["PSEM0"]["R1"] - t["PSEM0"]["shR1"]), note="full"),
        dict(condition="own map, foreign state", B1=f(t["SROT"]["B1"]),
             R1F=f(t["SROT"]["R1"]),
             gap=f(t["SROT"]["R1"] - t["SROT"]["shR1"]), note=""),
        dict(condition="foreign map, own state", B1=f(t["SMAPR"]["B1"]),
             R1F=f(t["SMAPR"]["R1"]),
             gap=f(t["SMAPR"]["R1"] - t["SMAPR"]["shR1"]), note=""),
        dict(condition="foreign map, foreign state", B1=f(t["SBOTH"]["B1"]),
             R1F=f(t["SBOTH"]["R1"]),
             gap=f(t["SBOTH"]["R1"] - t["SBOTH"]["shR1"]), note=""),
        dict(condition="reader MLP + calibration", B1=f(t["MCMLP2"]["B1"]),
             R1F=f(t["MCMLP2"]["R1"]),
             gap=f(t["MCMLP2"]["R1"] - t["MCMLP2"]["shR1"]),
             note="20 fine-tune epochs"),
    ])

    # Per-fold ablation ranges (old released schema).
    keys = ["fold0_R1F", "fold1_R1F", "fold2_R1F", "fold3_R1F", "fold4_R1F",
            "fold5_R1F"]
    labels = {"Full (ours)": "Full", "- order evidence": "-order",
              "- normalization": "-normalization",
              "- length calibration": "-length_calibration",
              "- both": "-both", "- length penalty": "-length_penalty",
              "- map budget (K=100)": "-reader_map_K100",
              "- reader map (K=0)": "-shared_K0"}
    rows = []
    for name, m in ablate:
        wins_r1 = int(sum(t["PSEM0"]["folds"][i] > m["folds"][i]
                          for i in range(6)))
        wins_b1 = int(sum(t["PSEM0"]["folds_b1"][i] > m["folds_b1"][i]
                          for i in range(6)))
        row = dict(configuration=labels[name])
        row.update({k: f(v) for k, v in zip(keys, m["folds"])})
        row.update(mean_R1F=f(m["R1"]), min_R1F=f(m["R1_min"]),
                   max_R1F=f(m["R1_max"]),
                   wins_R1F="" if name.startswith("Full") else wins_r1,
                   wins_B1="" if name.startswith("Full") else wins_b1)
        rows.append(row)
    write("T19_ablation_folds.csv", ["configuration"] + keys
          + ["mean_R1F", "min_R1F", "max_R1F", "wins_R1F", "wins_B1"], rows)

    # ZuCo 2.0 main rows.
    write("T7_zuco2_main.csv",
          ["setting", "B1", "B2", "B3", "B4", "R1F", "AUC", "nway4",
           "readers", "n_readers"], [
        dict(setting="full recipe semantic", B1=f(t2["PZ20"]["B1"]),
             B2=f(t2["PZ20"]["B2"]), B3=f(t2["PZ20"]["B3"]),
             B4=f(t2["PZ20"]["B4"]), R1F=f(t2["PZ20"]["R1"]),
             AUC=round(t2["PZ20"]["AUC"], 3), nway4=f(t2["PZ20"]["W4"]),
             readers=t2["PZ20"]["nwin"], n_readers=18),
        dict(setting="full-bank fusion", B1=f(t2["PZ2"]["B1"]),
             B2=f(t2["PZ2"]["B2"]), B3=f(t2["PZ2"]["B3"]),
             B4=f(t2["PZ2"]["B4"]), R1F=f(t2["PZ2"]["R1"]),
             AUC=round(t2["PZ2"]["AUC"], 3), nway4=f(t2["PZ2"]["W4"]),
             readers=t2["PZ2"]["nwin"], n_readers=18),
    ])

    # Distractor-bank control.
    write("T27_external_bank_2k.csv",
          ["condition", "B1", "B2", "B3", "B4", "R1F", "AUC", "nway4",
           "readers", "gap"], [
        dict(condition="fusion", B1=f(t["AB2DIST"]["B1"]),
             B2=f(t["AB2DIST"]["B2"]), B3=f(t["AB2DIST"]["B3"]),
             B4=f(t["AB2DIST"]["B4"]), R1F=f(t["AB2DIST"]["R1"]),
             AUC=round(t["AB2DIST"]["AUC"], 3), nway4=f(t["AB2DIST"]["W4"]),
             readers="12/12",
             gap=f(t["AB2DIST"]["R1"] - t["AB2DIST"]["shR1"])),
        dict(condition="length prior (no EEG)", B1=19.51, B2=2.99, B3=0.46,
             B4=0.15, R1F=13.45, AUC=0.500, nway4=25.0, readers="0/12",
             gap=0.0),
    ])

    # Per-fold main results, real and shuffled (new full-bank file).
    rows = []
    for condition, m in (("fusion", t["PALL"]), ("semantic", t["PSEM0"])):
        for i in range(6):
            rows.append(dict(condition=condition, fold=i,
                             real_B1=f(m["folds_b1"][i]),
                             real_R1F=f(m["folds"][i]),
                             shuf_R1F=f(m["folds_shuf"][i]),
                             gap=f(m["folds"][i] - m["folds_shuf"][i]),
                             auc=round(m["folds_auc"][i], 3)))
    write("T35_per_fold_fullbank.csv",
          ["condition", "fold", "real_B1", "real_R1F", "shuf_R1F", "gap",
           "auc"], rows)


    # Prior audit.
    write("T36_prior_audit.csv",
          ["prior", "B1", "B2", "B3", "B4", "R1F", "note"], [
        dict(prior="random sentence", B1=16.32, B2=3.66, B3=1.08, B4=0.43,
             R1F=10.72, note="uniform same-bank draw"),
        dict(prior="most frequent sentence", B1=15.61, B2=4.82, B3=1.60,
             B4=0.64, R1F=10.70, note="mode"),
        dict(prior="restricted length prior", B1=18.10, B2=5.27, B3=1.60,
             B4=0.62, R1F=13.34, note="50 most frequent"),
        dict(prior="length prior (tie order)", B1=f(t["PPRIOR"]["B1"]),
             B2=f(t["PPRIOR"]["B2"]), B3=f(t["PPRIOR"]["B3"]),
             B4=f(t["PPRIOR"]["B4"]), R1F=f(t["PPRIOR"]["R1"]),
             note="closest to support mean length"),
        dict(prior="length prior (frequency tie-break)",
             B1=f(t["PRIORFREQ"]["B1"]), B2=f(t["PRIORFREQ"]["B2"]),
             B3=f(t["PRIORFREQ"]["B3"]), B4=f(t["PRIORFREQ"]["B4"]),
             R1F=f(t["PRIORFREQ"]["R1"]), note="0.05 frequency weight"),
        dict(prior="support-unigram soft-F1 prior",
             B1=f(t["TEXTPRIOR"]["B1"]), B2=f(t["TEXTPRIOR"]["B2"]),
             B3=f(t["TEXTPRIOR"]["B3"]), B4=f(t["TEXTPRIOR"]["B4"]),
             R1F=f(t["TEXTPRIOR"]["R1"]), note="no EEG"),
    ])

    # Word-level open-vocabulary retrieval.
    def word_stats(tag: str, side: str) -> dict:
        out = {}
        for path in _files(z1, tag):
            d = json.load(open(path))
            key = [x for x in d if x.endswith("_" + side)][0][:-len(side) - 1]
            r = d[key + "_" + side]
            for k in ("word_recall@1", "word_recall@5", "word_recall@10",
                      "word_mrr", "word_n", "word_vocab"):
                out.setdefault(k, []).append(float(r[k]))
        return {k: float(np.mean(v)) for k, v in out.items()}

    wr, wsh = word_stats("WORD5K", "real"), word_stats("WORD5K", "shuf")
    write("T37_word_open.csv",
          ["condition", "W1", "W5", "W10", "MRR", "n_words", "vocab",
           "chance_W10"], [
        dict(condition="real EEG", W1=f(100 * wr["word_recall@1"]),
             W5=f(100 * wr["word_recall@5"]),
             W10=f(100 * wr["word_recall@10"]), MRR=f(wr["word_mrr"]),
             n_words=int(wr["word_n"]), vocab=int(wr["word_vocab"]),
             chance_W10=f(100 / wr["word_vocab"])),
        dict(condition="shuffled EEG", W1=f(100 * wsh["word_recall@1"]),
             W5=f(100 * wsh["word_recall@5"]),
             W10=f(100 * wsh["word_recall@10"]), MRR=f(wsh["word_mrr"]),
             n_words=int(wsh["word_n"]), vocab=int(wsh["word_vocab"]),
             chance_W10=f(100 / wsh["word_vocab"])),
    ])

    # Word-map learners.
    write("T38_modelclass.csv",
          ["method", "B1", "R1F", "AUC", "nway4"], [
        dict(method="ridge (semantic)", B1=f(t["PSEM0"]["B1"]),
             R1F=f(t["PSEM0"]["R1"]), AUC=round(t["PSEM0"]["AUC"], 3),
             nway4=f(t["PSEM0"]["W4"])),
        dict(method="reader MLP (one budget)", B1=f(t["MCMLP2"]["B1"]),
             R1F=f(t["MCMLP2"]["R1"]), AUC=round(t["MCMLP2"]["AUC"], 3),
             nway4=f(t["MCMLP2"]["W4"])),
        # Validation-selected from the 512/1024 width sweep at 40 epochs;
        # dumps under results/modelclass_grid/test.
        dict(method="reader MLP (tuned 512/40)", B1=20.14, R1F=15.75,
             AUC=0.546, nway4=30.65),
        dict(method="DEEPER-style dual encoder", B1=13.41, R1F=12.65,
             AUC=0.518, nway4=26.6),
        dict(method="calibrated fusion", B1=f(t["PALL"]["B1"]),
             R1F=f(t["PALL"]["R1"]), AUC=round(t["PALL"]["AUC"], 3),
             nway4=f(t["PALL"]["W4"])),
    ])

    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
