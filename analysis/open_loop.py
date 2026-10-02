"""Open-loop expert action imitation metrics on complete test episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from utils.data import DatasetController, expand_feature_labels, get_data, transform_to_sequence
from utils.normalization_limits import OMEGA_MAX, OMEGA_MIN

from .io import software_metadata, write_result_bundle
from .metrics import mae, mse, rmse
from .models import architecture_name, load_model_bundle


def _resolve_dataset_path(path: str | Path, project_root: Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def prepare_test_arrays(
    config: dict[str, Any],
    project_root: Path,
    dataset_path: str | Path | None = None,
    max_episodes: int | None = None,
    seed: int = 42,
    dataset_split: str = "test",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset_cfg = config["dataset"]
    selected_path = dataset_path or dataset_cfg.get(f"{dataset_split}_path")
    if selected_path is None:
        raise KeyError(f"Saved model config has no dataset.{dataset_split}_path; pass --dataset-path.")
    selected_path = _resolve_dataset_path(selected_path, project_root)
    normalization_path = dataset_cfg.get("normalization_dataset_path", dataset_cfg.get("train_path"))
    if normalization_path is not None:
        normalization_path = _resolve_dataset_path(normalization_path, project_root)

    inputs, outputs = get_data(
        input_labels=dataset_cfg["input_labels"],
        output_labels=dataset_cfg["output_labels"],
        path=str(selected_path),
        normalized=dataset_cfg.get("normalized", True),
        bebop_model=dataset_cfg.get("bebop_model", "bebop2"),
        normalization_dataset_path=str(normalization_path) if normalization_path else None,
    )
    episode_indices = np.arange(inputs.shape[0], dtype=np.int64)
    if max_episodes is not None and max_episodes < inputs.shape[0]:
        episode_indices = np.sort(np.random.default_rng(seed).choice(inputs.shape[0], max_episodes, replace=False))
        inputs = inputs[episode_indices]
        outputs = outputs[episode_indices]

    if config.get("sequencing", {}).get("value", False):
        seq_len = int(config["sequencing"].get("seq_len", 1))
        inputs = transform_to_sequence(inputs, seq_len)
        outputs = outputs[:, :, seq_len - 1:]
    if dataset_cfg.get("with_delay", False):
        delay = int(dataset_cfg.get("delay_steps", 2))
        if delay <= 0:
            raise ValueError("dataset.delay_steps must be positive when with_delay is enabled.")
        inputs = inputs[:, :, :-delay, :] if inputs.ndim == 4 else inputs[:, :, :-delay]
        outputs = outputs[:, :, delay:]
    dataset = DatasetController(inputs, outputs)
    return dataset.input.numpy(), dataset.output.numpy(), episode_indices


def predict_open_loop(
    model: torch.nn.Module,
    inputs: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    predictions = []
    for start in range(0, len(inputs), batch_size):
        batch = torch.as_tensor(inputs[start:start + batch_size], dtype=torch.float32, device=device)
        batch, timespans = model._split_time_channel(batch)
        with torch.inference_mode():
            prediction = model._forward_open_loop(batch, timespans=timespans, stepwise=True)
        predictions.append(prediction.detach().cpu().numpy())
    return np.concatenate(predictions, axis=0) if predictions else np.empty_like(inputs[..., :0])


def open_loop_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    metrics: dict[str, Any] = {
        "open_loop_mse": float(mse(prediction, target)),
        "open_loop_rmse": float(rmse(prediction, target)),
        "open_loop_mae": float(mae(prediction, target)),
        "action_space": "dimensionless motor command fraction; targets are already in [0,1] and are not output-normalized",
    }
    error = prediction - target
    for index in range(target.shape[-1]):
        metrics[f"motor_{index + 1}_mse"] = float(np.mean(np.square(error[..., index])))
        metrics[f"motor_{index + 1}_rmse"] = float(np.sqrt(metrics[f"motor_{index + 1}_mse"]))
        metrics[f"motor_{index + 1}_mae"] = float(np.mean(np.abs(error[..., index])))
    rpm_scale = float(OMEGA_MAX - OMEGA_MIN)
    metrics["equivalent_target_rpm_rmse_unclipped"] = float(rmse(prediction * rpm_scale, target * rpm_scale))
    applied = np.clip(prediction, 0.0, 1.0)
    metrics["applied_clipped_action_mse"] = float(mse(applied, target))
    metrics["applied_equivalent_target_rpm_rmse"] = float(rmse(applied * rpm_scale, target * rpm_scale))
    metrics["prediction_out_of_range_fraction"] = float(np.mean((prediction < 0.0) | (prediction > 1.0)))
    return metrics


def evaluate_open_loop(
    checkpoint: str | Path,
    project_root: Path,
    output_dir: Path,
    device: torch.device,
    config_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    max_episodes: int | None = None,
    seed: int = 42,
    save_predictions: bool = True,
    dataset_split: str = "test",
) -> tuple[dict[str, Any], dict[str, Any]]:
    model, config, checkpoint_path, config_file = load_model_bundle(
        checkpoint, project_root, device, config_path=config_path
    )
    inputs, targets, indices = prepare_test_arrays(
        config, project_root, dataset_path=dataset_path, max_episodes=max_episodes,
        seed=seed, dataset_split=dataset_split,
    )
    predictions = predict_open_loop(model, inputs, device=device)
    summary = open_loop_metrics(predictions, targets)
    episode_rows = []
    for local_index, dataset_index in enumerate(indices):
        row = {"episode_id": int(dataset_index)}
        row.update(open_loop_metrics(predictions[local_index], targets[local_index]))
        episode_rows.append(row)
    selected_dataset = dataset_path or config["dataset"].get(f"{dataset_split}_path")
    metadata = {
        **software_metadata(project_root),
        "analysis": "open_loop_behavioural_cloning",
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_file),
        "architecture": architecture_name(config),
        "training_seed": config.get("training", {}).get("seed"),
        "evaluation_seed": seed,
        "dataset_split": dataset_split,
        "dataset_path": str(_resolve_dataset_path(selected_dataset, project_root)),
        "evaluation_episodes": len(indices),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "device": str(device),
        "normalization": "inputs follow saved training config; motor command targets are not normalized by get_data",
        "sample_efficiency": config.get("sample_efficiency", {}),
        "training": config.get("training_metadata", {}),
    }
    steps = None
    if save_predictions:
        steps = {
            "episode_ids": indices,
            "predictions": predictions.astype(np.float32),
            "targets": targets.astype(np.float32),
        }
    write_result_bundle(output_dir, metadata, episode_rows, summary, steps=steps)
    return summary, metadata
