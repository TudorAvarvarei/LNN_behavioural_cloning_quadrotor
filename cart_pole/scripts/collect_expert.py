#!/usr/bin/env python
"""Tune-check the LQR expert, collect BC datasets, and record the classical
baseline's performance/robustness reference.

The expert always acts on ground truth; datasets record per-condition
observations. Train/val datasets use disjoint seeds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cartpole_lnn.envs import make_env
from cartpole_lnn.eval import ExpertController, rollout, run_all_sweeps
from cartpole_lnn.experts import LQRExpert, collect_dataset
from cartpole_lnn.utils import save_json

PERTURB = {"magnitude": 5.0, "duration": 3, "n_impulses": 2}


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = Path("results")
    (out / "expert_data").mkdir(parents=True, exist_ok=True)

    # 1) verify the expert is actually good (not a strawman)
    env = make_env("full", perturb=PERTURB, init_range=0.1)
    expert = LQRExpert(env)
    print("LQR K:", np.round(expert.K, 3))
    res = rollout(ExpertController(expert), env, n_episodes=50, seed=123)
    print("LQR perf:", {k: (round(v[0], 3), round(v[1], 3)) for k, v in res["summary"].items()})
    assert res["summary"]["length"][0] > 490, "LQR expert failing episodes — tune Q/R before collecting data"
    save_json(res["summary"], out / "lqr_baseline" / "performance.json")
    pd.DataFrame(res["metrics"]).to_csv(out / "lqr_baseline" / "performance.csv", index=False)

    # noisy-exploration version of the expert (what BC actually clones)
    res_noisy = rollout(ExpertController(expert, noise_std=0.1), env, n_episodes=50, seed=321)
    print("LQR+noise perf:", {k: (round(v[0], 3), round(v[1], 3)) for k, v in res_noisy["summary"].items()})
    save_json(res_noisy["summary"], out / "lqr_baseline" / "performance_noisy.json")

    # robustness reference: LQR reading the (noisy/partial) observation
    sweeps = run_all_sweeps(ExpertController(expert, use_obs=True), "full", n_episodes=20)
    sweeps.to_csv(out / "lqr_baseline" / "robustness.csv", index=False)

    # 2) BC datasets: 140 train + 30 val episodes per condition (~70k/15k steps)
    for obs_type in ["full", "partial", "pixel"]:
        for split, n_ep, seed in [("train", 140, 1000), ("val", 30, 5000)]:
            stats = collect_dataset(
                obs_type,
                n_episodes=n_ep,
                seed=seed,
                out_path=out / "expert_data" / f"{obs_type}_{split}.npz",
                noise_std_action=0.1,
                init_range=0.1,
                perturb=PERTURB,
            )
            print(obs_type, split, stats)


if __name__ == "__main__":
    main()
