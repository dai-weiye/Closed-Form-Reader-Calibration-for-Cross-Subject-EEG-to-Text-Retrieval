from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TASKS = {
    "task1-SR": ("q3zws", ["task1- SR", "Matlab files"]),
    "task2-NR": ("q3zws", ["task2 - NR", "Matlab files"]),
    "task3-TSR": ("q3zws", ["task3 - TSR", "Matlab files"]),
    "task2-NR-2.0": ("2urht", ["task1 - NR", "Matlab files"]),
    "task3-TSR-2.0": ("2urht", ["task2 - TSR", "Matlab files"]),
}


def curl(url: str, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    command = ["curl", "-g", "-4", "-sS", "--retry", "3", "--max-time", "120", * (extra or []), url]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="ignore").strip())
    return result


def api_json(url: str) -> dict:
    return json.loads(curl(url).stdout)


def list_children(folder_url: str) -> list[dict]:
    items = []
    url = folder_url + "?page[size]=100"
    while url:
        payload = api_json(url)
        items.extend(payload["data"])
        url = payload.get("links", {}).get("next")
    return items


def resolve_folder(node: str, names: list[str]) -> str:
    url = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/"
    for name in names:
        match = next(
            (item for item in list_children(url) if item["attributes"]["name"] == name),
            None,
        )
        if match is None:
            raise FileNotFoundError(f"OSF folder not found: {name}")
        url = match["relationships"]["files"]["links"]["related"]["href"]
    return url


def download(url: str, dest: Path, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(6):
        start = dest.stat().st_size if dest.exists() else 0
        if start == expected_size:
            print(f"skip {dest.name} (already complete)", flush=True)
            return
        if start > expected_size:
            dest.unlink()
            start = 0

        command = [
            "curl", "-g", "-4", "-L", "-sS", "--fail",
            "--connect-timeout", "30",
            "--speed-time", "60", "--speed-limit", "10000",
            "--retry", "100", "--retry-all-errors", "--retry-delay", "2",
        ]
        if start:
            command += ["-C", "-"]
        command += ["-o", str(dest), url]
        print(f"downloading {dest.name} ({start / 1e9:.2f}/{expected_size / 1e9:.2f} GB)", flush=True)
        result = subprocess.run(command)
        if result.returncode != 0:
            raise RuntimeError(f"curl failed for {dest.name}")

        actual = dest.stat().st_size
        if actual == expected_size:
            return
        if actual > expected_size:
            print(f"size overflow for {dest.name}, restarting", flush=True)
            dest.unlink()

    raise RuntimeError(f"could not download {dest} to the expected size")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--out", default=str(ROOT / "data" / "raw" / "ZuCo"))
    parser.add_argument("--subjects", default=None, help="comma separated, e.g. ZAB,ZDM")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    node, names = TASKS[args.task]
    folder = resolve_folder(node, names)
    files = [item for item in list_children(folder) if item["attributes"]["kind"] == "file"]
    files = [item for item in files if item["attributes"]["name"].endswith(".mat")]

    if args.subjects:
        keep = {s.strip() for s in args.subjects.split(",") if s.strip()}
        files = [
            item
            for item in files
            if item["attributes"]["name"].replace("results", "").split("_")[0] in keep
        ]

    total = sum(item["attributes"]["size"] for item in files)
    print(f"{args.task}: {len(files)} files, {total / 1e9:.2f} GB")

    dest_dir = Path(args.out) / args.task / "Matlab_files"
    ordered = sorted(files, key=lambda x: x["attributes"]["name"])
    if args.dry_run:
        for item in ordered:
            print(f"  {item['attributes']['name']}  {item['attributes']['size'] / 1e6:.1f} MB")
        return

    def run(item: dict) -> None:
        name = item["attributes"]["name"]
        download(item["links"]["download"], dest_dir / name, item["attributes"]["size"])
        print(f"finished {name}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(run, ordered))

    if not args.dry_run:
        print(f"done: {dest_dir}")


if __name__ == "__main__":
    sys.exit(main())
