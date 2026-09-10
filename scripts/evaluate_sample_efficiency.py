#!/usr/bin/env python3
"""Summarize already-trained 25/50/100% complete-trajectory experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.sample_efficiency import summarize_fraction_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect sample-efficiency evaluation bundles. Training is intentionally not launched."
    )
    parser.add_argument("result_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize_fraction_results(args.result_dirs, args.output_dir)
    print(f"Wrote {len(rows)} fraction conditions to {args.output_dir}")


if __name__ == "__main__":
    main()
