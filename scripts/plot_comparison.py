#!/usr/bin/env python3
"""Regenerate architecture/sample-efficiency/robustness plots from tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.plotting import plot_comparison_csv, plot_robustness_csv, plot_sample_efficiency_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--kind", choices=["comparison", "sample_efficiency", "robustness"], default="comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--level-key", help="Required for robustness.")
    args = parser.parse_args()
    if args.kind == "comparison":
        outputs = plot_comparison_csv(args.csv_path, args.output_dir)
    elif args.kind == "sample_efficiency":
        outputs = plot_sample_efficiency_csv(args.csv_path, args.output_dir)
    else:
        if not args.level_key:
            raise SystemExit("--level-key is required for robustness plots.")
        outputs = [plot_robustness_csv(args.csv_path, args.level_key, args.output_dir / "robustness_success.png")]
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
