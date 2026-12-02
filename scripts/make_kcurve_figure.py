"""Regenerate the calibration curve from the frozen calibration-budget CSV."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    figures = Path(__file__).resolve().parents[1] / "drafts" / "figures"
    subprocess.run([sys.executable, str(figures / "result_figures.py"), "kcurve"],
                   check=True)
