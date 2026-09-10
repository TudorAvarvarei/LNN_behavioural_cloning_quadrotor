#!/usr/bin/env python3
"""Regenerate figures from saved evaluation data without simulation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.plotting import plot_result_directory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    for path in plot_result_directory(args.result_dir):
        print(path)


if __name__ == "__main__":
    main()
