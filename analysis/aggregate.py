"""Cross-checkpoint aggregation with explicit seed/episode uncertainty."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .io import read_csv, read_json, write_csv, write_json
from .statistics import aggregate_training_seeds, wilson_interval


DEFAULT_METRICS = (
    "hover_success_rate",
    "settling_time_mean",
    "steady_state_position_error_mean",
    "final_velocity_magnitude_mean",
    "control_effort_rms_mean",
    "action_delta_rms_mean",
    "open_loop_mse",
)


def aggregate_result_directories(
    result_dirs: Iterable[Path],
    output_dir: Path,
    metrics: Iterable[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    result_dirs = list(result_dirs)
    checkpoint_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for result_dir in result_dirs:
        if not (result_dir / "metadata.json").exists() and (result_dir / "closed_loop" / "metadata.json").exists():
            result_dir = result_dir / "closed_loop"
        metadata = read_json(result_dir / "metadata.json")
        summary = read_json(result_dir / "summary.json")
        row = {
            "result_dir": str(result_dir),
            "architecture": metadata.get("architecture", "unknown"),
            "training_seed": metadata.get("training_seed", "unknown"),
            "checkpoint_path": metadata.get("checkpoint_path"),
            "initialization_source": metadata.get("initialization_source", metadata.get("training", {}).get("initialization_source", "scratch_or_unknown")),
            **summary,
        }
        if "success_count" in summary and "episodes" in summary:
            low, high = wilson_interval(int(summary["success_count"]), int(summary["episodes"]))
            row.update({"episode_success_wilson95_low": low, "episode_success_wilson95_high": high})
        checkpoint_rows.append(row)
        episode_file = result_dir / "episodes.csv"
        if episode_file.exists():
            for episode in read_csv(episode_file):
                episode_rows.append({
                    **episode,
                    "architecture": row["architecture"],
                    "training_seed": row["training_seed"],
                    "checkpoint_path": row["checkpoint_path"],
                })
    seed_summaries = []
    for metric in metrics:
        seed_summaries.extend(aggregate_training_seeds(checkpoint_rows, metric))
    payload = {
        "checkpoint_results": checkpoint_rows,
        "seed_level_aggregation": seed_summaries,
        "uncertainty_note": "Wilson intervals use evaluation episodes within a checkpoint. Student-t intervals use checkpoint/training-seed means.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "checkpoints.csv", checkpoint_rows)
    write_csv(output_dir / "episodes.csv", episode_rows)
    write_csv(output_dir / "seed_summary.csv", seed_summaries)
    write_json(output_dir / "summary.json", payload)
    write_json(output_dir / "metadata.json", {
        "analysis": "checkpoint_and_training_seed_aggregation",
        "input_result_directories": [str(path) for path in result_dirs],
        "episode_uncertainty": "Wilson interval",
        "training_seed_uncertainty": "Student-t interval over seed-level means",
    })
    return payload
