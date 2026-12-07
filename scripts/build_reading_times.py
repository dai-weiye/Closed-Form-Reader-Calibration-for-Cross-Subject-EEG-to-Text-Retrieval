"""Extract per-sentence total reading time (sum of word TRT) from raw ZuCo mats.

Writes a pickle {subject: {sentence_text: total_trt_ms}} used by
wbag_decode.py --shuffle-mode duration to match donors on reading time.
"""
from __future__ import annotations

import glob
import pickle
import re
from pathlib import Path

import numpy as np
import scipy.io as sio


def total_trt(sentence) -> float:
    words = getattr(sentence, "word", None)
    if not isinstance(words, np.ndarray):
        return float("nan")
    total = 0.0
    seen = False
    for word in words.flat:
        trt = getattr(word, "TRT", None)
        if isinstance(trt, (int, float)) and np.isfinite(trt):
            total += float(trt)
            seen = True
    return total if seen else float("nan")


def main() -> None:
    out: dict[str, dict[str, float]] = {}
    files = sorted(glob.glob("data/raw/ZuCo/*/Matlab_files/*.mat"))
    if not files:
        raise SystemExit("no raw ZuCo mats under data/raw/ZuCo")
    for path in files:
        subject = re.search(r"results([A-Z0-9]+)_", Path(path).name).group(1)
        mat = sio.loadmat(
            path, squeeze_me=True, struct_as_record=False,
            variable_names=["sentenceData"],
        )
        rows = {}
        for sentence in mat["sentenceData"]:
            content = str(getattr(sentence, "content", "")).strip()
            if content:
                rows[content] = total_trt(sentence)
        out.setdefault(subject, {}).update(rows)
        print(f"{subject} {Path(path).name}: {len(rows)} sentences", flush=True)
    Path("data/reading_times.pkl").write_bytes(pickle.dumps(out))
    print(f"wrote data/reading_times.pkl ({sum(len(v) for v in out.values())} entries)", flush=True)


if __name__ == "__main__":
    main()
