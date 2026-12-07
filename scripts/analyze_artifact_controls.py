"""Summarize six-fold frontal-ablation dumps and reader-level sign tests."""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_dir(root: Path, tag: str) -> dict:
    paths = sorted(glob.glob(str(root / tag / "fold*.json")),
                   key=lambda p: int(re.search(r"fold(\d+)", p).group(1)))
    if len(paths) != 6:
        return None
    real_rows, shuf_rows = [], []
    per: dict[str, list[tuple[float, float]]] = {}
    fold_r, fold_s = [], []
    for path in paths:
        d = json.load(open(path))
        key = [x for x in d if x.endswith("_real")][0][:-5]
        r, s = d[key + "_real"], d[key + "_shuf"]
        real_rows.append(r)
        shuf_rows.append(s)
        fold_r.append(100.0 * r["rouge1_f"])
        fold_s.append(100.0 * s["rouge1_f"])
        for x, y, sub in zip(r["sem_cos_rows"], s["sem_cos_rows"],
                             r["row_subjects"]):
            per.setdefault(str(sub), []).append((float(x), float(y)))

    def mean(key, rs):
        return 100.0 * float(np.mean([x[key] for x in rs]))

    reader_auc = {}
    wins = ties = total = 0
    for sub in sorted(per):
        a = np.array([p[0] for p in per[sub]])
        b = np.array([p[1] for p in per[sub]])
        wa = int((a > b).sum())
        ti = int((a == b).sum())
        reader_auc[sub] = (wa + 0.5 * ti) / len(a)
        wins += wa
        ties += ti
        total += len(a)
    fold_auc = []
    for path in paths:
        d = json.load(open(path))
        key = [x for x in d if x.endswith("_real")][0][:-5]
        a = np.asarray(d[key + "_real"]["sem_cos_rows"], float)
        b = np.asarray(d[key + "_shuf"]["sem_cos_rows"], float)
        fold_auc.append(float(((a - b > 0).sum() + 0.5 * ((a - b) == 0).sum()) / len(a)))
    fr = np.array(fold_r)
    fs = np.array(fold_s)
    gaps = fr - fs
    return {
        "R1": float(fr.mean()), "shR1": float(fs.mean()),
        "gap": float(fr.mean() - fs.mean()),
        "gap_folds": gaps, "fold_auc": np.array(fold_auc),
        "AUC": (wins + 0.5 * ties) / total,
        "nwin": int((np.array(list(reader_auc.values())) > 0.5).sum()),
        "nreaders": len(reader_auc), "reader_auc": reader_auc,
        "B1": mean("bleu_1", real_rows),
        "shB1": mean("bleu_1", shuf_rows),
    }


def signflip_p(gaps: np.ndarray) -> float:
    """Exact two-sided sign-flip p for the mean of six fold differences."""
    obs = abs(gaps.mean())
    n = len(gaps)
    cnt = 0
    for mask in range(1 << n):
        signs = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)])
        if abs((gaps * signs).mean()) >= obs - 1e-12:
            cnt += 1
    return cnt / (1 << n)


def binom_p(k: int, n: int) -> float:
    """One-sided sign-test p for k of n above the null (p=.5)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def main() -> None:
    base = ROOT / "results" / "final_fullbank" / "zuco1"
    abl = ROOT / "results" / "artifact_controls"
    rows = []
    spec = [
        ("Fusion global (all channels)", base, "PALL"),
        ("Fusion length-matched (all)", base, "PLEN"),
        ("Fusion fixation-matched (all)", base, "PFIX"),
        ("Fusion duration 200ms (all)", base, "PDUR"),
        ("EEG-only global (all)", base, "AB2A0"),
        ("EEG-only fixation (all)", base, "A0FIX"),
        ("EEG-only duration 200ms (all)", base, "A0DUR"),
        ("Fusion global, frontal16 dropped", abl, "FUS_GLOBAL_FR16"),
        ("Fusion duration, frontal16 dropped", abl, "FUS_DUR_FR16"),
        ("EEG-only global, frontal16 dropped", abl, "A0_GLOBAL_FR16"),
        ("EEG-only duration, frontal16 dropped", abl, "A0_DUR_FR16"),
        ("Fusion global, frontal26 dropped", abl, "FUS_GLOBAL_FR26"),
        ("Fusion fixation, frontal26 dropped", abl, "FUS_FIX_FR26"),
        ("Fusion duration, frontal26 dropped", abl, "FUS_DUR_FR26"),
        ("EEG-only global, frontal26 dropped", abl, "A0_GLOBAL_FR26"),
        ("EEG-only fixation, frontal26 dropped", abl, "A0_FIX_FR26"),
        ("EEG-only duration, frontal26 dropped", abl, "A0_DUR_FR26"),
    ]
    sys.path.insert(0, str(ROOT / "scripts"))
    import refresh_fullbank_tables as R

    for label, root, tag in spec:
        if root == base:
            t = R.load(root, tag)
            r = {
                "R1": t["R1"], "shR1": t["shR1"],
                "gap": t["R1"] - t["shR1"],
                "gap_folds": t["folds"] - t["folds_shuf"],
                "AUC": t["AUC"], "nwin": t["nwin"],
                "nreaders": t["nreaders"], "B1": t["B1"],
                "shB1": t["shB1"],
            }
        else:
            r = load_dir(root, tag)
            if r is None:
                print(f"MISSING {tag}")
                continue
        p = signflip_p(r["gap_folds"])
        rows.append((label, r, p))
        print(f"{label:44s} gap {r['gap']:+.2f} AUC {r['AUC']:.3f} "
              f"readers {r['nwin']}/{r['nreaders']} p_fold {p:.3f} "
              f"R1 {r['R1']:.2f} shR1 {r['shR1']:.2f} B1 {r['B1']:.2f}")
    out = ROOT / "results" / "artifact_controls" / "summary.json"
    out.write_text(json.dumps([
        {"label": l, "tag": s[2], **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                     for k, v in r.items()}, "p_fold": p}
        for (l, r, p), s in zip(rows, spec[:len(rows)])
    ], indent=1))
    import csv
    with open(ROOT / "results" / "artifact_controls" / "summary.csv", "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "R1F", "shR1F", "gap", "AUC",
                    "readers", "nreaders", "p_fold"])
        for (l, r, p), s in zip(rows, spec[:len(rows)]):
            w.writerow([l, f"{r['R1']:.2f}", f"{r['shR1']:.2f}",
                        f"{r['gap']:+.2f}", f"{r['AUC']:.3f}",
                        f"{r['nwin']}/{r['nreaders']}", r["nreaders"],
                        f"{p:.3f}"])
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
