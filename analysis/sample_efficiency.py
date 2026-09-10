"""Deterministic complete-trajectory subset selection and summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import hashlib

import numpy as np

from .io import read_json, write_csv, write_json


def trajectory_subset_indices(total_trajectories: int, fraction: float, seed: int) -> np.ndarray:
    if total_trajectories < 0:
        raise ValueError("total_trajectories cannot be negative.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1].")
    if fraction == 1.0:
        return np.arange(total_trajectories, dtype=np.int64)
    count = max(1, int(round(total_trajectories * fraction)))
    indices = np.random.default_rng(seed).permutation(total_trajectories)[:count]
    return np.sort(indices.astype(np.int64, copy=False))


def select_complete_trajectories(
    inputs: np.ndarray,
    outputs: np.ndarray,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if inputs.shape[0] != outputs.shape[0]:
        raise ValueError("Input/output trajectory counts differ.")
    indices = trajectory_subset_indices(inputs.shape[0], fraction, seed)
    if fraction == 1.0:
        # Preserve exact full-dataset behavior, including memory layout.
        return inputs, outputs, indices
    return inputs[indices], outputs[indices], indices


def subset_metadata(indices: np.ndarray, timesteps: int, requested_fraction: float, total: int, seed: int) -> dict[str, Any]:
    indices = np.asarray(indices, dtype=np.int64)
    metadata = {
        "subsampled": bool(requested_fraction < 1.0),
        "requested_fraction": float(requested_fraction),
        "actual_fraction": float(len(indices) / total) if total else float("nan"),
        "subset_seed": int(seed),
        "total_trajectories": int(total),
        "selected_trajectories": int(len(indices)),
        "transitions_per_trajectory": int(timesteps),
        "selected_transitions": int(len(indices) * timesteps),
        "selection_algorithm": "numpy.default_rng(seed).permutation(total)[:round(total*fraction)], sorted",
        "trajectory_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
    }
    if len(indices) <= 1000:
        metadata["trajectory_indices"] = indices.tolist()
    return metadata


def summarize_fraction_results(result_dirs: Iterable[Path], output_dir: Path) -> list[dict[str, Any]]:
    result_dirs = list(result_dirs)
    rows = []
    for result_dir in result_dirs:
        if (result_dir / "metadata.json").exists():
            metadata = read_json(result_dir / "metadata.json")
            summary = read_json(result_dir / "summary.json")
        else:
            metadata_dir = result_dir / "closed_loop" if (result_dir / "closed_loop" / "metadata.json").exists() else result_dir / "open_loop"
            metadata = read_json(metadata_dir / "metadata.json")
            summary = read_json(result_dir / "combined_summary.json")
        sample = metadata.get("sample_efficiency", metadata.get("training", {}).get("sample_efficiency", {}))
        rows.append({
            "result_dir": str(result_dir),
            "architecture": metadata.get("architecture"),
            "training_seed": metadata.get("training_seed"),
            "dataset_fraction": sample.get("actual_fraction", sample.get("requested_fraction", 1.0)),
            "training_trajectories": sample.get("selected_trajectories"),
            "training_transitions": sample.get("selected_transitions"),
            "open_loop_mse": summary.get("open_loop_mse"),
            "validation_mse": metadata.get("training", {}).get("best_validation_loss"),
            "hover_success_rate": summary.get("hover_success_rate"),
            "settling_time_mean": summary.get("settling_time_mean"),
            "steady_state_position_error_mean": summary.get("steady_state_position_error_mean"),
            "best_epoch": metadata.get("training", {}).get("best_epoch"),
            "training_wall_seconds": metadata.get("training", {}).get("wall_seconds"),
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "sample_efficiency.csv", rows)
    write_json(output_dir / "sample_efficiency.json", {"conditions": rows})
    write_json(output_dir / "metadata.json", {
        "analysis": "sample_efficiency_summary",
        "input_result_directories": [str(path) for path in result_dirs],
        "selection_unit": "complete_trajectory",
    })
    return rows
