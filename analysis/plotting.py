"""Plots reconstructed solely from saved result files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .io import read_csv, read_json


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_result_directory(result_dir: Path) -> list[Path]:
    figures = result_dir / "figures"
    figures.mkdir(exist_ok=True)
    summary = read_json(result_dir / "summary.json")
    metadata = read_json(result_dir / "metadata.json")
    outputs: list[Path] = []
    plt = _matplotlib()

    steps_file = result_dir / "steps.npz"
    if steps_file.exists() and metadata.get("analysis") == "closed_loop_fixed_hover":
        with np.load(steps_file, allow_pickle=False) as steps:
            if len(steps["episode_id"]):
                episode = int(np.min(steps["episode_id"]))
                keep = steps["episode_id"] == episode
                figure, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
                axes[0].plot(steps["time"][keep], steps["position_error"][keep])
                axes[0].set_ylabel("||p-p*||")
                axes[1].plot(steps["time"][keep], steps["velocity_magnitude"][keep])
                axes[1].set_ylabel("||v||")
                axes[2].plot(steps["time"][keep], steps["angular_rate_magnitude"][keep])
                axes[2].set_ylabel("||omega||")
                axes[2].set_xlabel("time [s]")
                for axis in axes:
                    axis.grid(True, alpha=0.3)
                event_bits = metadata.get("event_bits", {})
                for event_name in ("dropout_onset", "dropout_restoration", "perturbation_onset", "perturbation_recovery"):
                    bit = event_bits.get(event_name)
                    if bit is None:
                        continue
                    event_rows = np.flatnonzero(keep & ((steps["event_code"] & int(bit)) != 0))
                    if event_rows.size:
                        event_time = float(steps["time"][event_rows[0]])
                        for axis in axes:
                            axis.axvline(event_time, linestyle="--", alpha=0.55, label=event_name)
                if axes[0].get_legend_handles_labels()[0]:
                    axes[0].legend(fontsize=7)
                figure.tight_layout()
                path = figures / "representative_convergence.png"
                figure.savefig(path, dpi=160)
                plt.close(figure)
                outputs.append(path)
            if "hidden" in steps and steps["hidden"].shape[1]:
                norm = np.linalg.norm(steps["hidden"], axis=1)
                figure, axis = plt.subplots(figsize=(8, 3))
                axis.plot(steps["time"], norm)
                axis.set(xlabel="time [s]", ylabel="||h||", title="Recorded recurrent-state norm")
                axis.grid(True, alpha=0.3)
                figure.tight_layout()
                path = figures / "hidden_norm.png"
                figure.savefig(path, dpi=160)
                plt.close(figure)
                outputs.append(path)

    episodes_file = result_dir / "episodes.csv"
    if episodes_file.exists() and metadata.get("analysis") == "closed_loop_fixed_hover":
        rows = read_csv(episodes_file)
        counts: dict[str, int] = {}
        for row in rows:
            reason = row.get("failure_reason", "unknown")
            counts[reason] = counts.get(reason, 0) + 1
        if counts:
            figure, axis = plt.subplots(figsize=(7, 3.5))
            axis.bar(list(counts), list(counts.values()))
            axis.set_ylabel("episodes")
            axis.tick_params(axis="x", rotation=25)
            figure.tight_layout()
            path = figures / "failure_breakdown.png"
            figure.savefig(path, dpi=160)
            plt.close(figure)
            outputs.append(path)

    if metadata.get("analysis") == "open_loop_behavioural_cloning":
        names = [key for key in summary if key.startswith("motor_") and key.endswith("_rmse") and "delta" not in key]
        if names:
            figure, axis = plt.subplots(figsize=(6, 3.5))
            axis.bar(names, [summary[name] for name in names])
            axis.set_ylabel("action RMSE")
            axis.tick_params(axis="x", rotation=25)
            figure.tight_layout()
            path = figures / "open_loop_motor_rmse.png"
            figure.savefig(path, dpi=160)
            plt.close(figure)
            outputs.append(path)
    return outputs


def plot_robustness_csv(csv_path: Path, level_key: str, output_path: Path) -> Path:
    rows = read_csv(csv_path)
    levels = np.asarray([float(row[level_key]) for row in rows])
    success = np.asarray([float(row["hover_success_rate"]) for row in rows])
    order = np.argsort(levels)
    plt = _matplotlib()
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(levels[order], success[order], marker="o")
    axis.set(xlabel=level_key, ylabel="hover success rate", ylim=(0, 1.05))
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_comparison_csv(csv_path: Path, output_dir: Path) -> list[Path]:
    """Plot all available main comparison metrics from one saved CSV."""
    rows = read_csv(csv_path)
    if not rows:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [row.get("label") or row.get("architecture") or str(index) for index, row in enumerate(rows)]
    metrics = {
        "open_loop_mse": "Open-loop action MSE",
        "hover_success_rate": "Hover success rate",
        "settling_time_mean": "Settling time [s]",
        "final_position_error_mean": "Final position error",
        "steady_state_position_error_mean": "Steady-state position error",
        "final_velocity_magnitude_mean": "Final velocity magnitude",
        "rms_velocity_mean": "RMS velocity",
        "control_effort_transient_mean": "Transient RMS action",
        "control_effort_hover_mean": "Hover RMS action",
        "smoothness_transient_mean": "Transient RMS action delta",
        "smoothness_hover_mean": "Hover RMS action delta",
        "latency_mean_seconds": "Mean inference latency [s]",
    }
    plt = _matplotlib()
    outputs = []
    for key, ylabel in metrics.items():
        if not any(row.get(key) not in {None, "", "None"} for row in rows):
            continue
        values = [float(row[key]) if row.get(key) not in {None, "", "None"} else np.nan for row in rows]
        figure, axis = plt.subplots(figsize=(max(6, len(rows) * 0.8), 3.7))
        axis.bar(labels, values)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=25)
        axis.grid(True, axis="y", alpha=0.3)
        figure.tight_layout()
        path = output_dir / f"{key}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        outputs.append(path)
    return outputs


def plot_sample_efficiency_csv(csv_path: Path, output_dir: Path) -> list[Path]:
    rows = read_csv(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("open_loop_mse", "hover_success_rate", "settling_time_mean", "steady_state_position_error_mean")
    architectures = sorted({row.get("architecture", "unknown") for row in rows})
    plt = _matplotlib()
    outputs = []
    for metric in metrics:
        figure, axis = plt.subplots(figsize=(6, 4))
        plotted = False
        for architecture in architectures:
            selected = [row for row in rows if row.get("architecture", "unknown") == architecture and row.get(metric) not in {None, "", "None"}]
            if not selected:
                continue
            selected.sort(key=lambda row: float(row["dataset_fraction"]))
            axis.plot(
                [float(row["dataset_fraction"]) for row in selected],
                [float(row[metric]) for row in selected], marker="o", label=architecture,
            )
            plotted = True
        if plotted:
            axis.set(xlabel="training dataset fraction", ylabel=metric)
            axis.grid(True, alpha=0.3)
            axis.legend()
            figure.tight_layout()
            path = output_dir / f"sample_efficiency_{metric}.png"
            figure.savefig(path, dpi=160)
            outputs.append(path)
        plt.close(figure)
    return outputs


def plot_saliency_npz(npz_path: Path, output_dir: Path, observation_labels: list[str] | None = None) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    plt = _matplotlib()
    with np.load(npz_path, allow_pickle=False) as data:
        for key in data.files:
            if not (key.endswith("mean_absolute") or key.startswith("lag_saliency")):
                continue
            values = data[key]
            figure, axis = plt.subplots(figsize=(max(6, values.shape[1] * 0.35), 4))
            image = axis.imshow(values, aspect="auto", cmap="magma")
            axis.set_title(key)
            axis.set_xlabel("observation")
            if observation_labels and len(observation_labels) == values.shape[1]:
                axis.set_xticks(np.arange(len(observation_labels)))
                axis.set_xticklabels(observation_labels, rotation=60, ha="right", fontsize=7)
            axis.set_ylabel("motor" if values.shape[0] == 4 else "lag")
            figure.colorbar(image, ax=axis)
            figure.tight_layout()
            path = output_dir / f"{key}.png"
            figure.savefig(path, dpi=160)
            plt.close(figure)
            outputs.append(path)
    return outputs


def plot_stability_eigenvalues(npz_path: Path, output_path: Path) -> Path:
    with np.load(npz_path, allow_pickle=False) as data:
        values = data["closed_loop"]
    plt = _matplotlib()
    figure, axis = plt.subplots(figsize=(5, 5))
    angle = np.linspace(0, 2 * np.pi, 400)
    axis.plot(np.cos(angle), np.sin(angle), linestyle="--", color="gray", label="unit circle")
    axis.scatter(values.real, values.imag, s=16)
    axis.set(xlabel="real", ylabel="imaginary", title="Local closed-loop eigenvalues")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_event_windows_csv(csv_path: Path, output_dir: Path) -> list[Path]:
    rows = read_csv(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    events = sorted({row["event"] for row in rows})
    internal_signals = sorted({
        key for row in rows for key in row
        if key.startswith("internal_") and key.endswith("_mean")
    })
    signals = (
        "position_error", "velocity_magnitude", "angular_rate_magnitude",
        "hidden_displacement", "action_norm", "action_delta_norm", *internal_signals,
    )
    plt = _matplotlib()
    outputs = []
    for event in events:
        event_rows = [row for row in rows if row["event"] == event]
        if not event_rows:
            continue
        figure, axes = plt.subplots(len(signals), 1, figsize=(7, 10), sharex=True)
        for episode in sorted({row["episode_id"] for row in event_rows}, key=int):
            episode_rows = [row for row in event_rows if row["episode_id"] == episode]
            episode_rows.sort(key=lambda row: float(row["relative_time"]))
            times = [float(row["relative_time"]) for row in episode_rows]
            for axis, signal in zip(axes, signals):
                axis.plot(
                    times,
                    [float(row[signal]) if row.get(signal) not in {None, ""} else np.nan for row in episode_rows],
                    alpha=0.35,
                )
        for axis, signal in zip(axes, signals):
            axis.axvline(0.0, linestyle="--", color="black", alpha=0.5)
            axis.set_ylabel(signal)
            axis.grid(True, alpha=0.3)
        axes[-1].set_xlabel("time relative to event [s]")
        figure.suptitle(event)
        figure.tight_layout()
        path = output_dir / f"event_{event}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        outputs.append(path)
    return outputs


def plot_latent_drift(npz_path: Path, output_path: Path) -> Path:
    """Plot episode-mean paired hidden drift for bias and noise conditions."""

    plt = _matplotlib()
    figure, axis = plt.subplots(figsize=(7, 4))
    with np.load(npz_path, allow_pickle=False) as data:
        for condition in ("bias", "noise"):
            steps = data[f"{condition}_step"]
            drift = data[f"{condition}_hidden_drift"]
            unique_steps = np.unique(steps)
            means = np.asarray([np.mean(drift[steps == step]) for step in unique_steps])
            stds = np.asarray([np.std(drift[steps == step]) for step in unique_steps])
            times = np.asarray([np.mean(data[f"{condition}_time"][steps == step]) for step in unique_steps])
            axis.plot(times, means, label=condition)
            axis.fill_between(times, means - stds, means + stds, alpha=0.2)
    axis.set(xlabel="episode time [s]", ylabel="paired hidden drift", title="Bias vs zero-mean-noise latent drift")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path
