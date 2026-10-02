#!/usr/bin/env python3
"""Analyze saved recurrent rollouts, probes, and optional policy saliency."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.io import read_json, software_metadata, write_csv, write_json
from analysis.linear_probe import evaluate_linear_probe
from analysis.models import architecture_name, load_model_bundle
from analysis.plotting import plot_event_windows_csv, plot_saliency_npz
from analysis.recurrent_analysis import activity_by_phase, event_aligned_windows, hidden_state_summary, ncp_group_activity
from analysis.sensitivity import aggregate_jacobians, finite_history_saliency, instantaneous_action_jacobian
from utils.data import get_norm_vectors
from utils.quadrotor_sim import input_labels_without_time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path, help="Closed-loop result directory with steps.npz.")
    parser.add_argument("--checkpoint", help="Required for saliency/lag analysis; defaults to metadata checkpoint.")
    parser.add_argument("--config")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe-test-fraction", type=float, default=0.25)
    parser.add_argument("--probe-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extreme-threshold", type=float, default=10.0)
    parser.add_argument("--saliency-samples-per-phase", type=int, default=0)
    parser.add_argument("--max-lag", type=int, default=0)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--event-window", default="-0.5,1.0", help="Physical seconds before,after each saved event.")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir / "recurrent_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = read_json(args.result_dir / "metadata.json")
    with np.load(args.result_dir / "steps.npz", allow_pickle=False) as loaded:
        steps = {key: loaded[key] for key in loaded.files}
    if "hidden" not in steps or steps["hidden"].shape[1] == 0:
        raise SystemExit("No recurrent state was saved. Rerun evaluation with --record-hidden; MLP has no recurrent state.")

    hidden = steps["hidden"]
    result = {
        "architecture": metadata.get("architecture"),
        "hidden_summary": hidden_state_summary(hidden, args.extreme_threshold),
        "activity_by_phase": activity_by_phase(hidden, steps["phase_code"]),
        "linear_probe": evaluate_linear_probe(
            hidden, steps["state_world"], steps["episode_id"], steps["phase_code"],
            test_fraction=args.probe_test_fraction, seed=args.seed, alpha=args.probe_alpha,
        ),
        "probe_interpretation": {},
    }
    labels = metadata.get("observation_labels", [])
    if not set(("vx", "vy", "vz")).issubset(labels):
        result["probe_interpretation"]["partial_observation_no_velocity"] = "velocity grouped R2 measures recurrent decodability without direct velocity input"
    if not set(("p", "q", "r")).issubset(labels):
        result["probe_interpretation"]["partial_observation_no_angular_rates"] = "angular-rate grouped R2 measures recurrent decodability without direct p,q,r input"
    if metadata.get("ncp_wiring"):
        result["ncp_group_activity"] = ncp_group_activity(hidden, metadata["ncp_wiring"])
    internal_keys = [key for key in steps if key.startswith("internal_")]
    internal_phase_rows = []
    if internal_keys:
        result["internal_quantities_by_phase"] = {}
        for key in internal_keys:
            result["internal_quantities_by_phase"][key] = {}
            for code, phase_name in ((0, "recovery"), (1, "approach"), (2, "stabilized_hover")):
                values = steps[key][steps["phase_code"] == code]
                if values.size and np.any(np.isfinite(values)):
                    finite = values[np.isfinite(values)]
                    aggregate = {
                        "finite_values": int(finite.size),
                        "overall_mean": float(np.mean(finite)),
                        "overall_std": float(np.std(finite)),
                        "overall_median": float(np.median(finite)),
                        "overall_q25": float(np.quantile(finite, 0.25)),
                        "overall_q75": float(np.quantile(finite, 0.75)),
                        "overall_min": float(np.min(finite)),
                        "overall_max": float(np.max(finite)),
                    }
                    result["internal_quantities_by_phase"][key][phase_name] = {
                        "per_neuron_mean": np.nanmean(values, axis=0),
                        "per_neuron_std": np.nanstd(values, axis=0),
                        **aggregate,
                    }
                    internal_phase_rows.append({
                        "quantity": key[len("internal_"):],
                        "phase": phase_name,
                        "timesteps": int(values.shape[0]),
                        "neurons": int(values.shape[1]) if values.ndim > 1 else 1,
                        **aggregate,
                    })
        result["internal_quantity_interpretation"] = {
            "phase_statistics": "Computed over all finite neuron-by-timestep values in each phase; use the median and IQR when distributions are skewed.",
            "definitions": metadata.get("internal_quantity_definitions", {}),
        }
        write_csv(output_dir / "internal_quantities_by_phase.csv", internal_phase_rows)

    event_window_values = tuple(float(value) for value in args.event_window.split(","))
    if len(event_window_values) != 2:
        raise SystemExit("--event-window expects before,after in seconds.")
    event_rows = []
    event_bits = metadata.get("event_bits", {})
    for event_name, bit in event_bits.items():
        windows = event_aligned_windows(
            np.arange(len(hidden))[:, None], steps["episode_id"], steps["time"],
            steps["event_code"], int(bit), event_window_values,
        )
        for window in windows:
            episode = int(window["episode_id"][0])
            event_indices = window["values"].reshape(-1).astype(int)
            event_rows_for_episode = np.flatnonzero(
                (steps["episode_id"] == episode) & ((steps["event_code"] & int(bit)) != 0)
            )
            event_index = int(event_rows_for_episode[0])
            reference_index = event_index - 1
            if reference_index < 0 or steps["episode_id"][reference_index] != episode:
                reference_index = event_index
            for relative_time, row in zip(window["relative_time"], event_indices):
                event_row = {
                    "event": event_name,
                    "episode_id": episode,
                    "relative_time": float(relative_time),
                    "position_error": float(steps["position_error"][row]),
                    "velocity_magnitude": float(steps["velocity_magnitude"][row]),
                    "angular_rate_magnitude": float(steps["angular_rate_magnitude"][row]),
                    "hidden_norm": float(np.linalg.norm(hidden[row])),
                    "hidden_displacement": float(np.linalg.norm(hidden[row] - hidden[reference_index])),
                    "action_norm": float(np.linalg.norm(steps["action"][row])),
                    "action_delta_norm": (
                        float(np.linalg.norm(steps["action"][row] - steps["action"][row - 1]))
                        if row > 0 and steps["episode_id"][row - 1] == episode else 0.0
                    ),
                }
                for key in internal_keys:
                    if np.any(np.isfinite(steps[key][row])):
                        event_row[f"{key}_mean"] = float(np.nanmean(steps[key][row]))
                event_rows.append(event_row)
    write_csv(output_dir / "event_windows.csv", event_rows)
    result["event_analysis"] = {
        "window_seconds": event_window_values,
        "hidden_displacement_reference": "last saved recurrent state before the event (zero at episode-start events)",
        "events_with_samples": sorted({row["event"] for row in event_rows}),
        "rows": len(event_rows),
    }

    saliency_payload = {}
    if args.saliency_samples_per_phase > 0 or args.max_lag > 0:
        checkpoint = args.checkpoint or metadata.get("checkpoint_path")
        config_argument = args.config or metadata.get("config_path")
        device = torch.device(args.device)
        model, config, _, _ = load_model_bundle(
            checkpoint, args.project_root.resolve(), device, config_path=config_argument
        )
        use_sequencing = bool(config.get("sequencing", {}).get("value", False))
        hidden_sizes = [int(value) for value in metadata.get("hidden_component_sizes", [])]
        base_labels = input_labels_without_time(config["dataset"]["input_labels"])
        norm_path = config["dataset"].get("normalization_dataset_path", config["dataset"].get("train_path"))
        if norm_path is not None and not Path(norm_path).is_absolute():
            norm_path = str((args.project_root / norm_path).resolve())
        norm_min, norm_max = get_norm_vectors(base_labels, config["dataset"].get("bebop_model"), norm_path)
        input_ranges = (norm_max - norm_min).reshape(-1)

        if args.saliency_samples_per_phase > 0:
            by_phase = {}
            for code, name in ((0, "recovery"), (1, "approach"), (2, "hover")):
                candidates = np.flatnonzero(steps["phase_code"] == code)
                if not len(candidates):
                    continue
                selected = candidates[np.linspace(0, len(candidates) - 1, min(args.saliency_samples_per_phase, len(candidates)), dtype=int)]
                jacobians = []
                for row in selected:
                    incoming = None
                    if row > 0 and steps["episode_id"][row - 1] == steps["episode_id"][row]:
                        incoming = hidden[row - 1]
                    jac = instantaneous_action_jacobian(
                        model, steps["model_input"][row], incoming, hidden_sizes,
                        float(steps["dt"][row]), use_sequencing, device, input_ranges,
                    )
                    jacobians.append(jac["physical_observation_jacobian"])
                summary = aggregate_jacobians(jacobians)
                by_phase[name] = {key: value for key, value in summary.items()}
                saliency_payload[f"saliency_{name}_mean"] = summary["mean"]
                saliency_payload[f"saliency_{name}_std"] = summary["std"]
                saliency_payload[f"saliency_{name}_mean_absolute"] = summary["mean_absolute"]
            result["instantaneous_saliency"] = {
                "space": "physical observation coordinates; incoming recurrent state held fixed",
                "by_phase": by_phase,
            }

        if args.max_lag > 0:
            lag_results = {}
            for code, name in ((0, "recovery"), (1, "approach"), (2, "hover")):
                candidates = np.flatnonzero(steps["phase_code"] == code)
                chosen = None
                for row in candidates[::-1]:
                    episode_rows = np.flatnonzero(steps["episode_id"] == steps["episode_id"][row])
                    position = int(np.flatnonzero(episode_rows == row)[0])
                    if position >= args.max_lag:
                        chosen = (row, episode_rows, position)
                        break
                if chosen is None:
                    continue
                row, episode_rows, position = chosen
                selected = episode_rows[position - args.max_lag:position + 1]
                prior = episode_rows[position - args.max_lag - 1] if position > args.max_lag else None
                initial_hidden = hidden[prior] if prior is not None else None
                lag = finite_history_saliency(
                    model, steps["model_input"][selected], steps["dt"][selected],
                    use_sequencing, device, initial_hidden, hidden_sizes,
                )
                lag_results[name] = lag
                saliency_payload[f"lag_saliency_{name}"] = lag
            result["lag_saliency"] = {
                "definition": "mean over motors of |du_t/dx_(t-k)| through recurrent unroll; lag zero is current input",
                "by_phase": lag_results,
            }
        result["model_architecture_verified"] = architecture_name(config)

    write_json(output_dir / "summary.json", result)
    write_json(output_dir / "metadata.json", {
        **software_metadata(args.project_root.resolve()),
        "analysis": "recurrent_hidden_probe_and_sensitivity",
        "source_result_dir": str(args.result_dir.resolve()),
        "checkpoint_path": args.checkpoint or metadata.get("checkpoint_path"),
        "architecture": metadata.get("architecture"),
        "evaluation_seed": args.seed,
        "probe_test_fraction": args.probe_test_fraction,
        "probe_alpha": args.probe_alpha,
        "event_window_seconds": event_window_values,
        "saliency_samples_per_phase": args.saliency_samples_per_phase,
        "maximum_lag": args.max_lag,
    })
    if saliency_payload:
        np.savez_compressed(output_dir / "saliency.npz", **saliency_payload)
        if args.plot:
            plot_saliency_npz(output_dir / "saliency.npz", output_dir / "figures", labels)
    if args.plot and event_rows:
        plot_event_windows_csv(output_dir / "event_windows.csv", output_dir / "figures")
    print(f"Recurrent analysis written to {output_dir}")


if __name__ == "__main__":
    main()
