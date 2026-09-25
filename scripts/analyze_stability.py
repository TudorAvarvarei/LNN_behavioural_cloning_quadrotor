#!/usr/bin/env python3
"""Finite-difference local augmented-state stability analysis near hover."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.io import read_csv, read_json, software_metadata, write_json
from analysis.models import load_model_bundle
from analysis.plotting import plot_stability_eigenvalues
from analysis.stability import (
    AugmentedMapContext,
    central_difference_jacobian,
    closed_loop_augmented_map,
    equilibrium_diagnostics,
    jacobian_spectrum,
    pack_augmented_state,
    recurrent_state_jacobian,
)


def _is_true(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--config")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--tail-seconds", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--force", action="store_true", help="Linearize despite failed equilibrium diagnostics.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir / "stability"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = read_json(args.result_dir / "metadata.json")
    episode_rows = read_csv(args.result_dir / "episodes.csv")
    if args.episode is None:
        successful = [int(row["episode_id"]) for row in episode_rows if _is_true(row.get("success", "false"))]
        if not successful:
            raise SystemExit("No successful episode is available for near-hover linearization.")
        episode = successful[0]
    else:
        episode = args.episode
    with np.load(args.result_dir / "steps.npz", allow_pickle=False) as loaded:
        steps = {key: loaded[key] for key in loaded.files}
    indices = np.flatnonzero(steps["episode_id"] == episode)
    if not len(indices):
        raise SystemExit(f"Episode {episode} does not exist in steps.npz.")
    terminal_world = steps["terminal_state_world"][episode]
    states_world = np.concatenate([steps["state_world"][indices], terminal_world[None, :]])
    state_times = np.concatenate([
        steps["time"][indices],
        [steps["time"][indices[-1]] + steps["dt"][indices[-1]]],
    ])
    hidden = steps.get("hidden")
    diagnostic = equilibrium_diagnostics(
        states_world, steps["action"][indices], None if hidden is None else hidden[indices],
        state_times, tail_seconds=args.tail_seconds,
    )
    status = {"episode": episode, "equilibrium_diagnostics": diagnostic}
    stability_metadata = {
        **software_metadata(args.project_root.resolve()),
        "analysis": "exploratory_local_closed_loop_stability",
        "source_result_dir": str(args.result_dir.resolve()),
        "checkpoint_path": args.checkpoint or metadata.get("checkpoint_path"),
        "architecture": metadata.get("architecture"),
        "episode": episode,
        "tail_seconds": args.tail_seconds,
        "relative_epsilon": args.epsilon,
    }
    write_json(output_dir / "metadata.json", stability_metadata)
    if not diagnostic["approximately_stationary"] and not args.force:
        status.update({
            "status": "refused_not_stationary",
            "reason": "Tail diagnostics do not support treating this rollout point as a fixed hover equilibrium. Use --force only for exploratory diagnostics.",
        })
        write_json(output_dir / "summary.json", status)
        print(status["reason"])
        return

    device = torch.device(args.device)
    checkpoint = args.checkpoint or metadata.get("checkpoint_path")
    config_argument = args.config or metadata.get("config_path")
    model, config, _, _ = load_model_bundle(checkpoint, args.project_root.resolve(), device, config_path=config_argument)
    simulator = metadata["simulator"]
    robustness = metadata.get("robustness", {})
    if int(simulator.get("actuator_delay_steps", 0)) > 0:
        raise SystemExit("Local stability for delayed rollouts requires the command FIFO in the augmented state and is not yet supported.")
    if float(simulator.get("dynamics_randomization_factor", 0.0)) > 0:
        raise SystemExit("Local stability for randomized rollouts requires the saved episode-specific derivative and is not yet supported.")
    if robustness.get("blank_observation_features"):
        raise SystemExit("Local stability for permanently blanked observations is not yet supported by the augmented map.")
    integration_dt = simulator.get("integration_dt")
    if integration_dt is not None and float(integration_dt) < float(simulator["control_dt"]):
        raise SystemExit("Local stability for physics-substepped rollouts is not yet supported by the augmented map.")
    if simulator["integration_method"].lower() in {"adams-bashforth", "adams-moulton"}:
        raise SystemExit("Local Jacobian is unsupported for Adams rollouts because steps.npz does not contain the previous derivative needed for a Markov augmented state.")
    row = int(indices[-1])
    hidden_sizes = [int(value) for value in metadata.get("hidden_component_sizes", [])]
    if hidden_sizes and hidden is None:
        raise SystemExit("Recurrent stability needs --record-hidden rollout data.")
    incoming_hidden = None
    if hidden_sizes:
        incoming_hidden = hidden[row - 1] if row > indices[0] else np.zeros(sum(hidden_sizes), dtype=np.float32)
    point = pack_augmented_state(steps["state_body"][row], incoming_hidden, steps["model_input"][row])
    norm_path = config["dataset"].get("normalization_dataset_path", config["dataset"].get("train_path"))
    if norm_path is not None and not Path(norm_path).is_absolute():
        norm_path = str((args.project_root / norm_path).resolve())
    context = AugmentedMapContext(
        model=model, config=config, device=device, normalization_dataset_path=norm_path,
        hidden_component_sizes=hidden_sizes,
        sequence_length=steps["model_input"][row].shape[0],
        integration_method=simulator["integration_method"],
        implicit_iterations=int(simulator.get("implicit_iterations", 1)),
        actual_dt=float(steps["dt"][row]),
        model_dt=(
            float(steps["dt"][row]) if simulator.get("model_timespan_mode") == "matched"
            else float(simulator.get("nominal_model_dt") or simulator["nominal_dt"])
        ),
    )
    function = lambda value: closed_loop_augmented_map(value, context)
    jacobian, numerical = central_difference_jacobian(function, point, args.epsilon)
    second_jacobian, second_numerical = central_difference_jacobian(function, point, args.epsilon * 10.0)
    spectrum = jacobian_spectrum(jacobian)
    second_spectrum = jacobian_spectrum(second_jacobian)
    recurrent_jacobian = None
    recurrent_spectrum = None
    if hidden_sizes:
        recurrent_jacobian = recurrent_state_jacobian(
            model, steps["model_input"][row], incoming_hidden, hidden_sizes,
            context.model_dt, bool(config.get("sequencing", {}).get("value", False)), device,
        )
        recurrent_spectrum = jacobian_spectrum(recurrent_jacobian)
    np.save(output_dir / "closed_loop_jacobian.npy", jacobian)
    np.save(output_dir / "closed_loop_jacobian_epsilon_x10.npy", second_jacobian)
    if recurrent_jacobian is not None:
        np.save(output_dir / "recurrent_state_jacobian.npy", recurrent_jacobian)
    np.savez_compressed(
        output_dir / "eigenvalues.npz",
        closed_loop=spectrum.pop("eigenvalues"),
        closed_loop_epsilon_x10=second_spectrum.pop("eigenvalues"),
        **({"recurrent": recurrent_spectrum.pop("eigenvalues")} if recurrent_spectrum else {}),
    )
    status.update({
        "status": "completed",
        "augmented_state": {
            "physical_state_dimensions": 19,
            "actuator_state_included_in_physical_state": True,
            "recurrent_state_dimensions": context.hidden_size,
            "observation_history_dimensions": context.history_size,
            "total_dimensions": len(point),
        },
        "finite_difference": numerical,
        "closed_loop_spectrum": spectrum,
        "epsilon_sensitivity": {
            "second_finite_difference": second_numerical,
            "second_spectrum": second_spectrum,
            "jacobian_relative_frobenius_difference": float(np.linalg.norm(jacobian - second_jacobian) / max(np.linalg.norm(jacobian), 1e-12)),
        },
        "recurrent_state_spectrum": recurrent_spectrum,
        "scope": "Exploratory local discrete-time linearization at one verified tail state; no claim of global nonlinear stability or a formal region of attraction.",
    })
    write_json(output_dir / "summary.json", status)
    if args.plot:
        plot_stability_eigenvalues(output_dir / "eigenvalues.npz", output_dir / "figures" / "closed_loop_eigenvalues.png")
    print(f"Stability diagnostics written to {output_dir}")


if __name__ == "__main__":
    main()
