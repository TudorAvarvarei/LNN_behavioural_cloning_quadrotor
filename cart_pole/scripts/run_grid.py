#!/usr/bin/env python
"""Run the full experiment grid: cells x seeds (+ BC sample-efficiency runs),
scheduled across GPUs with a bounded worker pool.

  python scripts/run_grid.py [--seeds 0 1 2 3] [--workers-per-gpu 1]
                             [--only bc_pixel_cnn rl_pixel_cnn] [--dry-run]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    "bc_full_direct", "bc_partial_direct", "bc_pixel_cnn", "bc_pixel_direct", "bc_pixel_mlp",
    "rl_full_direct", "rl_partial_direct", "rl_pixel_cnn", "rl_pixel_direct", "rl_pixel_mlp",
]
ABLATIONS = [
    "bc_pixel_cnn_fcwiring", "rl_pixel_cnn_fcwiring",
    "bc_pixel_cnn_ltc", "rl_pixel_cnn_ltc",
    "bc_pixel_cnn_ltc_fcwiring", "rl_pixel_cnn_ltc_fcwiring",
    "bc_full_direct_fcwiring", "rl_full_direct_fcwiring",
    "bc_partial_direct_fcwiring", "rl_partial_direct_fcwiring",
    "bc_full_direct_ltc_fcwiring", "rl_full_direct_ltc_fcwiring",
    "bc_partial_direct_ltc_fcwiring", "rl_partial_direct_ltc_fcwiring",
]
BASELINES = [
    f"{paradigm}_{condition}_{core}"
    for core in ("ctrnn", "rnn", "mlp", "gru", "lstm")
    for paradigm in ("bc", "rl")
    for condition in ("full_direct", "partial_direct", "pixel_cnn")
]
CONVFREE_RL = [
    "rl_pixel_direct_fcwiring",
    "rl_pixel_direct_ltc_fcwiring",
    "rl_pixel_direct_ctrnn",
    "rl_pixel_direct_rnn",
    "rl_pixel_direct_mlp",
    "rl_pixel_direct_gru",
    "rl_pixel_direct_lstm",
]
# BC sample-efficiency: pixel cells at reduced dataset sizes, 2 seeds
SAMPLE_EFF = [("bc_pixel_cnn", n) for n in (5000, 15000)] + [
    ("bc_pixel_direct", n) for n in (5000, 15000)
] + [("bc_pixel_mlp", n) for n in (5000, 15000)]


def build_jobs(seeds, only=None, skip_ablations=False):
    jobs = []
    for cell in CELLS + BASELINES + CONVFREE_RL + ([] if skip_ablations else ABLATIONS):
        if only is not None and cell not in only:
            continue
        for seed in seeds:
            jobs.append((cell, seed, None))
    for cell, n in SAMPLE_EFF:
        if only is not None and cell not in only:
            continue
        for seed in seeds[:2]:
            jobs.append((cell, seed, n))
    return jobs


def describe_failure(returncode):
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        detail = " Check kernel OOM messages and available RAM." if name == "SIGKILL" else ""
        return f"terminated by {name}.{detail}"
    return f"Python exited with code {returncode}; see the run log."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--baseline-only", action="store_true", help="run only CNN-controlled CT-RNN/RNN/MLP cells")
    selection.add_argument("--convfree-rl-only", action="store_true", help="run only raw-vision RL core comparisons")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bc-batch", type=int, help="Override batch size for pending BC jobs")
    ap.add_argument("--dataset-cache", type=Path, help="Directory for lossless memory-mapped BC data")
    ap.add_argument("--require-cuda", action="store_true", help="Fail instead of falling back to CPU")
    args = ap.parse_args()
    if args.workers_per_gpu < 1 or (args.bc_batch is not None and args.bc_batch < 1):
        ap.error("worker counts and batch sizes must be positive")
    known_cells = set(CELLS + BASELINES + CONVFREE_RL + ABLATIONS)
    if args.only is not None and set(args.only) - known_cells:
        ap.error(f"unknown cells: {sorted(set(args.only) - known_cells)}")

    if args.baseline_only:
        args.only = BASELINES if args.only is None else [c for c in args.only if c in BASELINES]
    elif args.convfree_rl_only:
        args.only = CONVFREE_RL if args.only is None else [c for c in args.only if c in CONVFREE_RL]

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    print(f"python={sys.executable}; torch={torch.__version__}; CUDA build={torch.version.cuda}; "
          f"CUDA available={torch.cuda.is_available()}", flush=True)
    if args.require_cuda and (devices == ["cpu"] or not torch.cuda.is_available()):
        ap.error("CUDA is required, but this Python environment cannot use it. Activate the GPU environment.")
    jobs = build_jobs(args.seeds, args.only, args.skip_ablations)
    # New runs write an explicit marker. Keep tau_summary as the legacy marker
    # for completed liquid runs produced before run_complete.json existed.
    todo = []
    for cell, seed, n in jobs:
        tag = f"seed{seed}" + (f"_n{n}" if n else "")
        run_dir = ROOT / "results" / cell / tag
        if (run_dir / "run_complete.json").exists() or (run_dir / "tau_summary.csv").exists():
            print(f"skip done: {cell}/{tag}")
        else:
            todo.append((cell, seed, n))
    missing = sorted({cell for cell, _, _ in todo if not (ROOT / "configs" / f"{cell}.yaml").is_file()})
    if missing:
        ap.error(f"missing configuration files: {missing}; update/run scripts/make_configs.py first")
    print(f"{len(todo)}/{len(jobs)} jobs to run on {', '.join(devices)}")
    if args.dry_run:
        for j in todo:
            print(j)
        return

    slots: list[tuple[subprocess.Popen, str] | None] = [None] * (len(devices) * args.workers_per_gpu)
    queue = list(todo)
    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    while queue or any(s is not None for s in slots):
        for i, slot in enumerate(slots):
            if slot is not None:
                proc, name = slot
                rc = proc.poll()
                if rc is None:
                    continue
                if rc != 0:
                    failures.append(name)
                    print(f"FAILED ({rc}): {name}: {describe_failure(rc)}", flush=True)
                    path = log_dir / f"{name.replace('/', '_')}.log"
                    if path.exists():
                        print("\n".join(path.read_text(errors="replace").splitlines()[-18:]), flush=True)
                else:
                    print(f"done: {name}", flush=True)
                slots[i] = None
            if slots[i] is None and queue:
                cell, seed, n = queue.pop(0)
                device = devices[i % len(devices)]
                tag = f"seed{seed}" + (f"_n{n}" if n else "")
                cmd = [
                    sys.executable, "-u", str(ROOT / "scripts" / "run_cell.py"),
                    "--config", str(ROOT / "configs" / f"{cell}.yaml"),
                    "--seed", str(seed), "--device", device,
                ]
                if n:
                    cmd += ["--max-transitions", str(n)]
                if cell.startswith("bc_"):
                    if args.bc_batch is not None:
                        cmd += ["--bc-batch", str(args.bc_batch)]
                    if args.dataset_cache is not None:
                        cmd += ["--dataset-cache", str(args.dataset_cache.resolve())]
                if args.require_cuda:
                    cmd += ["--require-cuda"]
                name = f"{cell}/{tag}"
                path = log_dir / f"{cell}_{tag}.log"
                if path.exists():
                    archive = log_dir / "archive"
                    archive.mkdir(exist_ok=True)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                    path.replace(archive / f"{cell}_{tag}_{stamp}.log")
                with path.open("w") as logf:
                    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
                slots[i] = (proc, name)
                print(f"start [{device}]: {name}", flush=True)
        time.sleep(5)
    print(f"all done, {len(failures)} failures: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
