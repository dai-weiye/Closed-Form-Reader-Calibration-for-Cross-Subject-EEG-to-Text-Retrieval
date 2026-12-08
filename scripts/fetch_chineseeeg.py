"""Resumable parallel download of the ChineseEEG filtered-EEG subset.

The pre-registered subset is runs 1-3 of ses-LittlePrince for all ten
subjects (12.7 GB total), plus the per-run events.tsv (stimulus timing) and
the run display tables from the authors' GitHub repository.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "chineseeeg" / "ds004952"
EVENTS = ROOT / "data" / "chineseeeg" / "events"
STIM = ROOT / "data" / "chineseeeg" / "stimuli"
S3 = "https://s3.amazonaws.com/openneuro.org/"
GH = ("https://raw.githubusercontent.com/ncclabsustech/"
      "Chinese_reading_task_eeg_processing/main/data/segmented_novel/")
WORKERS = 48
CHUNK = 8_000_000


def fetch_chunk(url: str, part: Path, start: int, end: int) -> None:
    want = end - start + 1
    for _ in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return
        with open(part, "ab") as fh:
            subprocess.run(
                ["curl", "-sL", "--max-time", "1200",
                 "-r", f"{start + have}-{end}", url],
                stdout=fh, check=False)
    if not part.exists() or part.stat().st_size != want:
        raise RuntimeError(f"{part}: {part.stat().st_size if part.exists() else 0} != {want}")


def fetch_file(key: str, size: int) -> None:
    dst = DEST / key
    if dst.exists() and dst.stat().st_size == size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    chunks = [(i, i * CHUNK, min(size, (i + 1) * CHUNK) - 1)
              for i in range((size + CHUNK - 1) // CHUNK)]
    parts = [dst.with_name(dst.name + f".part{i}") for i, _, _ in chunks]
    url = S3 + key
    with cf.ThreadPoolExecutor(max_workers=min(WORKERS, len(chunks))) as ex:
        futs = [ex.submit(fetch_chunk, url, p, a, b)
                for (_, a, b), p in zip(chunks, parts)]
        for f in futs:
            f.result()
    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as fh:
                while True:
                    b = fh.read(1 << 22)
                    if not b:
                        break
                    out.write(b)
            p.unlink()
    if dst.stat().st_size != size:
        raise RuntimeError(f"{dst}: {dst.stat().st_size} != {size}")
    print(f"done {key} ({size/1e6:.0f} MB)", flush=True)


def fetch_small(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sL", "--max-time", "300", url, "-o", str(dst)],
                   check=False)


def main() -> None:
    import sys
    runs = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3").split(",")]
    pat = "run-0[" + "".join(str(r) for r in runs) + "]_eeg\."
    manifest = json.loads((ROOT / "data" / "chineseeeg" / "manifest.json").read_text())
    sel = [(k, s) for k, s in manifest
           if "ses-LittlePrince" in k and re.search(pat, k)]
    print(f"EEG files {len(sel)} total {sum(s for _, s in sel)/1e9:.2f} GB",
          flush=True)
    for key, size in sel:
        fetch_file(key, size)

    subjects = sorted({k.split("/")[3] for k, _ in sel})
    for sub in subjects:
        for run in runs:
            name = (f"{sub}_ses-LittlePrince_task-reading_run-{run:02d}"
                    "_events.tsv")
            src = f"ds004952/{sub}/ses-LittlePrince/eeg/{name}"
            fetch_small(S3 + src, EVENTS / name)
    for run in runs:
        for kind in ("", "_display"):
            name = f"segmented_Chinense_novel_run_{run}{kind}.xlsx"
            fetch_small(GH + name, STIM / name)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
