#!/usr/bin/env python3
"""Aggregate checkpoint results while keeping seed and episode uncertainty separate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.aggregate import aggregate_result_directories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+", type=Path, help="Directories containing metadata.json and summary.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = aggregate_result_directories(args.result_dirs, args.output_dir)
    print(f"Aggregated {len(payload['checkpoint_results'])} checkpoints into {args.output_dir}")


if __name__ == "__main__":
    main()
