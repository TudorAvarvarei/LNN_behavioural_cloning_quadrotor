#!/usr/bin/env python3
"""Comparable local actor-memory e-folding times from saved RL or BC rollouts.

For a fixed saved observation, linearize the model's one-step recurrent map
J = d h_next / d h. A contracting spectral radius rho gives the local
e-folding time -dt / log(rho). This is not an intrinsic CfC/LTC/CT-RNN tau,
nor a closed-loop or global stability certificate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
for root in (str(WORKSPACE_ROOT), str(PROJECT_ROOT)):
    if root not in sys.path:
        sys.path.insert(0, root)

from analysis.models import load_model_bundle
from analysis.stability import recurrent_state_jacobian as bc_hidden_jacobian
from LNN_behavioural_cloning_quadrotor.rl.analysis.loading import load_model_and_env
from LNN_behavioural_cloning_quadrotor.rl.analysis.stability import recurrent_hidden_jacobian as rl_hidden_jacobian


def choose_samples(episode_ids: np.ndarray, max_episodes: int, samples_per_episode: int) -> list[tuple[int, float]]:
    """Choose equally weighted episodes and interior points, excluding resets."""

    episodes = np.unique(episode_ids)
    chosen = episodes[np.unique(np.rint(np.linspace(0, len(episodes) - 1, min(max_episodes, len(episodes)))).astype(int))]
    selected: list[tuple[int, float]] = []
    for episode in chosen:
        indices = np.flatnonzero(episode_ids == episode)[1:]
        if not len(indices):
            continue
        count = min(samples_per_episode, len(indices))
        fractions = np.array([0.5]) if count == 1 else np.linspace(0.25, 0.75, count)
        for fraction in fractions:
            selected.append((int(indices[round(float(fraction) * (len(indices) - 1))]), float(fraction)))
    return selected


def local_timescale(jacobian: np.ndarray, dt: float) -> tuple[float, float | None, str]:
    matrix = np.asarray(jacobian, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        return math.nan, None, "invalid_jacobian"
    rho = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    if not math.isfinite(rho):
        return rho, None, "invalid_spectrum"
    if rho == 0.0:
        return rho, 0.0, "instantaneous_local_decay"
    if rho >= 1.0:
        return rho, None, "noncontracting_local_linearization"
    return rho, -dt / math.log(rho), "contracting_local_linearization"


def load_rl(result_dir: Path, metadata: dict, steps: dict, device: str):
    if "hidden_state" not in steps or steps["hidden_state"].ndim != 2 or steps["hidden_state"].shape[1] == 0:
        raise ValueError("RL rollout has no actor hidden states; run nominal with --record-recurrent.")
    model, env, _, _ = load_model_and_env(
        metadata["checkpoint_path"], architecture=metadata["architecture"], device=device,
        seed=int(metadata["evaluation_seed"]), policy_dt=metadata.get("policy_dt"),
        env_overrides=dict(metadata.get("environment", {})),
    )
    env.close()
    model.policy.eval()

    def jacobian(index: int) -> tuple[np.ndarray, float]:
        value = rl_hidden_jacobian(model, steps["policy_observation"][index], steps["hidden_state"][index - 1])
        return value, float(metadata["dt"])

    return jacobian, metadata["architecture"]


def load_bc(result_dir: Path, metadata: dict, steps: dict, device: str):
    sizes = [int(value) for value in metadata.get("hidden_component_sizes", [])]
    hidden = steps.get("hidden")
    if not sizes or hidden is None or hidden.ndim != 2 or hidden.shape[1] != sum(sizes):
        raise ValueError("BC rollout has no recorded hidden states; rerun its closed-loop evaluation with --record-hidden.")
    model, config, _, _ = load_model_bundle(
        metadata["checkpoint_path"], PROJECT_ROOT, torch.device(device),
        config_path=metadata.get("config_path"),
    )
    model.eval()
    simulator = metadata["simulator"]
    use_sequencing = bool(config.get("sequencing", {}).get("value", False))
    if use_sequencing and steps["model_input"].shape[1] != 1:
        raise ValueError("This comparable one-step analysis requires a one-step BC model-input window.")

    def jacobian(index: int) -> tuple[np.ndarray, float]:
        physical_dt = float(steps["dt"][index])
        model_dt = (
            physical_dt if simulator.get("model_timespan_mode") == "matched"
            else float(simulator.get("nominal_model_dt") or simulator["nominal_dt"])
        )
        value = bc_hidden_jacobian(
            model, steps["model_input"][index], hidden[index - 1], sizes,
            model_dt, use_sequencing, torch.device(device),
        )
        return value, physical_dt

    return jacobian, metadata["architecture"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("rl", "bc"), required=True)
    parser.add_argument("--result", type=Path, required=True, help="Existing rollout directory with metadata.json and steps.npz")
    parser.add_argument("--output", type=Path, required=True, help="New analysis directory; existing summary is not overwritten")
    parser.add_argument("--max-episodes", type=int, default=20)
    parser.add_argument("--samples-per-episode", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace samples.csv and summary.json in an existing analysis directory.",
    )
    args = parser.parse_args()
    if args.max_episodes < 1 or args.samples_per_episode < 1:
        parser.error("--max-episodes and --samples-per-episode must be positive")
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        parser.error(f"Refusing to overwrite nonempty analysis directory: {args.output}")
    metadata = json.loads((args.result / "metadata.json").read_text(encoding="utf-8"))
    with np.load(args.result / "steps.npz", allow_pickle=False) as stored:
        steps = {key: stored[key] for key in stored.files}
    if "episode_id" not in steps:
        raise ValueError("Rollout has no episode_id array")
    samples = choose_samples(steps["episode_id"], args.max_episodes, args.samples_per_episode)
    if not samples:
        raise ValueError("No within-episode recurrent transitions are available")
    jacobian, architecture = (
        load_rl(args.result, metadata, steps, args.device)
        if args.domain == "rl" else load_bc(args.result, metadata, steps, args.device)
    )
    rows = []
    for number, (index, fraction) in enumerate(samples, 1):
        matrix, dt = jacobian(index)
        rho, tau, status = local_timescale(matrix, dt)
        rows.append({
            "episode_id": int(steps["episode_id"][index]),
            "sample_index": index,
            "episode_fraction": fraction,
            "physical_dt_s": dt,
            "hidden_dimensions": int(matrix.shape[0]),
            "spectral_radius": rho,
            "local_memory_tau_s": tau,
            "status": status,
        })
        print(f"{architecture}: sample {number}/{len(samples)} episode={rows[-1]['episode_id']} rho={rho:.5g} tau_s={tau}", flush=True)
    valid_tau = np.asarray([row["local_memory_tau_s"] for row in rows if row["local_memory_tau_s"] is not None], dtype=float)
    finite_rho = np.asarray([row["spectral_radius"] for row in rows if math.isfinite(row["spectral_radius"])], dtype=float)
    summary = {
        "domain": args.domain,
        "architecture": architecture,
        "result_dir": str(args.result.resolve()),
        "checkpoint_path": metadata["checkpoint_path"],
        "max_episodes": args.max_episodes,
        "samples_per_episode": args.samples_per_episode,
        "sampled_episode_ids": sorted({row["episode_id"] for row in rows}),
        "samples_requested": len(samples),
        "samples_computed": len(rows),
        "contracting_samples": len(valid_tau),
        "noncontracting_samples": sum(row["status"] == "noncontracting_local_linearization" for row in rows),
        "noncontracting_fraction": sum(row["status"] == "noncontracting_local_linearization" for row in rows) / len(rows),
        "local_memory_tau_median_s": float(np.median(valid_tau)) if len(valid_tau) else None,
        "local_memory_tau_q25_s": float(np.quantile(valid_tau, 0.25)) if len(valid_tau) else None,
        "local_memory_tau_q75_s": float(np.quantile(valid_tau, 0.75)) if len(valid_tau) else None,
        "spectral_radius_median": float(np.median(finite_rho)) if len(finite_rho) else None,
        "definition": "At a saved actor state and fixed observation, rho is the spectral radius of d h_next / d h. Local memory tau=-physical_dt/log(rho) only for 0<rho<1. This is not a cell's intrinsic tau, closed-loop settling time, or stability certificate.",
        "sampling_note": "Interior samples per evenly selected episode; points within an episode are correlated. Quartiles are descriptive, not uncertainty over training seeds.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
