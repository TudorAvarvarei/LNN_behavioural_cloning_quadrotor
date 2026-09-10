#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a controller from a single YAML configuration file.

This is the main training entrypoint for the refactored pipeline. The script:
1. loads the train/validation arrays described in `train_config.yaml`,
2. applies sequence slicing and optional delayed-input preprocessing,
3. reconstructs the requested network architecture from the config,
4. trains via the shared Lightning wrapper, and
5. exports both the best checkpoint and its exact resolved config.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

try:
    import lightning as L
except ImportError:
    import pytorch_lightning as L
import numpy as np
import torch
try:
    from lightning.pytorch.callbacks import ModelCheckpoint
except ImportError:
    from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from utils.ablation import DEFAULT_FEATURE_GROUPS, drop_features_from_labels, resolve_ablation_features
from utils.config import ensure_dir, load_yaml, save_yaml
from utils.data import DatasetController, get_data, transform_to_sequence
from utils.lightning import Lightning_Model
from utils.model_builder import build_controller_network, resolve_scale_factor
from analysis.sample_efficiency import select_complete_trajectories, subset_metadata


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _maybe_sequence(data: np.ndarray, seq_len: int) -> np.ndarray:
    return transform_to_sequence(data, seq_len) if seq_len > 0 else data


def _sanitize_name_part(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-").lower()


def _default_checkpoint_name(config: dict) -> str:
    parts: list[str] = []
    if config.get("mlp_block", {}).get("value", False):
        parts.append("mlpblock")
    elif config.get("conv_block", {}).get("value", False):
        parts.append("conv")

    model_cfg = config.get("model", {})
    model_type = str(model_cfg.get("type", "controller")).lower()
    parts.append(model_type)

    if model_type == "cfc":
        parts.append(str(model_cfg.get("cfc_mode", "default")))
    elif model_type == "ncp":
        ncp_cfg = model_cfg.get("ncp", {})
        inter_neurons = ncp_cfg.get("inter_neurons")
        command_neurons = ncp_cfg.get("command_neurons")
        if inter_neurons is not None and command_neurons is not None:
            parts.append(f"ncp{inter_neurons + command_neurons}")

    neurons = model_cfg.get("no_neurons_layer")
    if neurons is not None and model_type not in {"mlp", "ff_mlp", "nn", "ncp"}:
        parts.append(f"n{neurons}")

    scale_factor = resolve_scale_factor(config)
    if abs(scale_factor - 1.0) > 1e-9:
        parts.append(f"scale{scale_factor:g}")

    train_ablation_cfg = config.get("train_ablation", {})
    for tag in train_ablation_cfg.get("name_tags", []):
        parts.append(str(tag))

    model_dataset = config.get("dataset", {})
    parts.append(str(model_dataset.get("bebop_model", "bebop2")).strip())

    return "_".join(_sanitize_name_part(part) for part in parts if str(part).strip()) or "controller"


def _prepare_training_ablation(config: dict) -> dict:
    """
    Apply config-driven input-feature removal before any data is loaded.

    This is the training-time ablation path: the model is trained on a reduced
    input space, the reduced label list is persisted into the saved config, and
    the checkpoint name gets a `no_<group>` suffix.
    """
    ablation_cfg = config.setdefault("train_ablation", {})
    if not ablation_cfg.get("enabled", False):
        ablation_cfg["applied_groups"] = []
        ablation_cfg["applied_features"] = []
        ablation_cfg["removed_expanded_features"] = []
        ablation_cfg["name_tags"] = []
        return config

    requested_groups = list(ablation_cfg.get("remove_feature_groups", []))
    requested_features = list(ablation_cfg.get("remove_features", []))
    resolved_features = resolve_ablation_features(
        requested_groups + requested_features,
        feature_sets=ablation_cfg.get("feature_sets", DEFAULT_FEATURE_GROUPS),
    )

    filtered_labels, removed_expanded = drop_features_from_labels(
        config["dataset"]["input_labels"],
        resolved_features,
    )
    if not removed_expanded:
        raise ValueError("train_ablation was enabled, but no matching dataset input features were removed.")

    config["dataset"]["input_labels"] = filtered_labels
    ablation_cfg["applied_groups"] = requested_groups
    ablation_cfg["applied_features"] = resolved_features
    ablation_cfg["removed_expanded_features"] = removed_expanded

    name_tags = [f"no_{group}" for group in requested_groups]
    explicit_only = [
        feature for feature in resolved_features
        if feature not in resolve_ablation_features(requested_groups, ablation_cfg.get("feature_sets", DEFAULT_FEATURE_GROUPS))
    ]
    if explicit_only:
        name_tags.append("no_" + "-".join(_sanitize_name_part(feature) for feature in explicit_only))
    ablation_cfg["name_tags"] = name_tags
    return config


def _prepare_arrays(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset_cfg = config["dataset"]
    normalization_dataset_path = dataset_cfg.get(
        "normalization_dataset_path", dataset_cfg["train_path"]
    )
    # Training and validation use the same preprocessing path so saved configs
    # remain directly reusable at test and simulator time.
    train_input, train_output = get_data(
        input_labels=dataset_cfg["input_labels"],
        output_labels=dataset_cfg["output_labels"],
        path=dataset_cfg["train_path"],
        normalized=dataset_cfg.get("normalized", True),
        with_noise=dataset_cfg.get("with_noise", False),
        with_bias=dataset_cfg.get("with_bias", False),
        bebop_model=dataset_cfg.get("bebop_model", "bebop2"),
        normalization_dataset_path=normalization_dataset_path,
    )
    val_input, val_output = get_data(
        input_labels=dataset_cfg["input_labels"],
        output_labels=dataset_cfg["output_labels"],
        path=dataset_cfg["val_path"],
        normalized=dataset_cfg.get("normalized", True),
        bebop_model=dataset_cfg.get("bebop_model", "bebop2"),
        normalization_dataset_path=normalization_dataset_path,
    )

    # Sample-efficiency experiments select whole trajectories before any
    # sequence-window expansion.  The feature is disabled by default and the
    # 100% path returns the original arrays unchanged.
    sample_cfg = config.setdefault("sample_efficiency", {})
    sample_enabled = bool(sample_cfg.get("enabled", False))
    fraction = float(sample_cfg.get("fraction", 1.0)) if sample_enabled else 1.0
    subset_seed = int(sample_cfg.get("seed", config.get("training", {}).get("seed", 42)))
    total_trajectories = int(train_input.shape[0])
    timesteps = int(train_input.shape[2])
    train_input, train_output, subset_indices = select_complete_trajectories(
        train_input, train_output, fraction=fraction, seed=subset_seed
    )
    sample_cfg.update(subset_metadata(
        subset_indices, timesteps=timesteps, requested_fraction=fraction,
        total=total_trajectories, seed=subset_seed,
    ))
    sample_cfg["enabled"] = sample_enabled

    if config.get("sequencing", {}).get("value", False):
        seq_len = int(config["sequencing"]["seq_len"])
        # Convolutional and history-based models consume sliding windows rather
        # than raw trajectories, so labels are shifted to the final step.
        train_input = _maybe_sequence(train_input, seq_len)
        val_input = _maybe_sequence(val_input, seq_len)
        train_output = train_output[:, :, (seq_len - 1):]
        val_output = val_output[:, :, (seq_len - 1):]

    if dataset_cfg.get("with_delay", False):
        delay = int(dataset_cfg.get("delay_steps", 2))
        # Artificial sensor delay is implemented by trimming the newest inputs
        # and aligning the targets `delay` steps later in time.
        if train_input.ndim == 4:
            train_input = train_input[:, :, :-delay, :]
            val_input = val_input[:, :, :-delay, :]
        else:
            train_input = train_input[:, :, :-delay]
            val_input = val_input[:, :, :-delay]
        train_output = train_output[:, :, delay:]
        val_output = val_output[:, :, delay:]

    if train_input.shape[0] != train_output.shape[0] or train_input.shape[2] != train_output.shape[2]:
        raise ValueError(f"Training alignment mismatch: input {train_input.shape}, target {train_output.shape}")
    if val_input.shape[0] != val_output.shape[0] or val_input.shape[2] != val_output.shape[2]:
        raise ValueError(f"Validation alignment mismatch: input {val_input.shape}, target {val_output.shape}")

    for name, array in (("train_input", train_input), ("train_target", train_output),
                        ("val_input", val_input), ("val_target", val_output)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinite values.")
    for name, target in (("train_target", train_output), ("val_target", val_output)):
        if target.min() < -1e-6 or target.max() > 1.0 + 1e-6:
            raise ValueError(f"{name} motor commands are outside [0, 1].")

    if config.get("model", {}).get("type", "mlp") == "mlp":
        # (N, C, T) -> (N, T, C) -> (N*T, C)
        train_input = (train_input.transpose(0, 2, 1).reshape(-1, train_input.shape[1]))

        train_output = (train_output.transpose(0, 2, 1).reshape(-1, train_output.shape[1]))

        val_input = (val_input.transpose(0, 2, 1).reshape(-1, val_input.shape[1]))

        val_output = (val_output.transpose(0, 2, 1).reshape(-1, val_output.shape[1]))

    return train_input, train_output, val_input, val_output


def _resolve_dataset_path(path: str, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()


def _dataset_metadata(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    keys = ("dynamics_model", "tau", "rotor_yaw_sign", "omega_min", "omega_max")
    with np.load(path) as dataset:
        metadata = {}
        for key in keys:
            if key in dataset:
                value = np.asarray(dataset[key]).item()
                metadata[key] = value.decode() if isinstance(value, bytes) else value
        metadata["trajectories"] = int(dataset["dx"].shape[0])
        metadata["timesteps"] = int(dataset["dx"].shape[1])
    return metadata


def _validate_config(config: dict, project_root: Path) -> dict:
    dataset_cfg = config["dataset"]
    uses_dt = "dt" in dataset_cfg["input_labels"]
    if bool(dataset_cfg.get("dt_input", uses_dt)) != uses_dt:
        raise ValueError("dataset.dt_input must agree with whether `dt` is in dataset.input_labels.")
    metadata = {}
    for split in ("train", "val", "test"):
        key = f"{split}_path"
        if key in dataset_cfg:
            path = _resolve_dataset_path(dataset_cfg[key], project_root)
            metadata[split] = {"path": str(path), **_dataset_metadata(path)}

    normalization_path = _resolve_dataset_path(
        dataset_cfg.get("normalization_dataset_path", dataset_cfg["train_path"]),
        project_root,
    )
    metadata["normalization"] = {
        "path": str(normalization_path),
        **_dataset_metadata(normalization_path),
    }

    train_meta = metadata["train"]
    for split, split_meta in metadata.items():
        for key in ("dynamics_model", "tau", "rotor_yaw_sign"):
            if split_meta.get(key) != train_meta.get(key):
                raise ValueError(f"Dataset metadata differs between train and {split}: {key}")
    expected_tau = dataset_cfg.get("expected_tau")
    if expected_tau is not None and not np.isclose(float(train_meta.get("tau")), float(expected_tau)):
        raise ValueError(f"Dataset tau={train_meta.get('tau')} but expected_tau={expected_tau}.")
    expected_sign = dataset_cfg.get("expected_rotor_yaw_sign")
    if expected_sign is not None and train_meta.get("rotor_yaw_sign") != expected_sign:
        raise ValueError(
            f"Dataset rotor_yaw_sign={train_meta.get('rotor_yaw_sign')} but expected {expected_sign}."
        )
    config["dataset_metadata"] = metadata
    return config


def _git_commit(project_root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() or "unknown"


def _append_experiment_log(project_root: Path, record: dict) -> None:
    log_dir = ensure_dir(project_root / "experiments")
    with (log_dir / "training_runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _build_dataloaders(config: dict) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, int, int]:
    train_input, train_output, val_input, val_output = _prepare_arrays(config)
    train_set = DatasetController(train_input, train_output)
    val_set = DatasetController(val_input, val_output)

    # Stored dataset dimensions exclude the explicit time channel because the
    # recurrent modules receive `dt/t` separately through `timespans`.
    input_dim = int(train_set.input.shape[-1])
    if any(label in {"t", "dt"} for label in config["dataset"]["input_labels"]):
        input_dim -= 1
    output_dim = int(train_set.output.shape[-1])

    loader_cfg = config["dataloader"]
    loader_kwargs = {
        "batch_size": loader_cfg["batch_size"],
        "num_workers": loader_cfg["num_workers"],
        "pin_memory": loader_cfg["pin_memory"],
        "drop_last": loader_cfg["drop_last"],
    }
    train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, input_dim, output_dim


def train_controller(
    config_path: Path,
    project_root: Path,
    overrides: dict | None = None,
) -> Path:
    config = load_yaml(config_path)
    overrides = overrides or {}
    if overrides.get("model"):
        config["model"]["type"] = overrides["model"]
        if overrides["model"] == "mlp":
            config["conv_block"]["value"] = False
            config["mlp_block"]["value"] = False
            config["sequencing"]["value"] = False
            config["model"]["activation"] = "relu"
            config["dataset"]["dt_input"] = False
            config["dataset"]["input_labels"] = [label for label in config["dataset"]["input_labels"] if label != "dt"]
            config["dataloader"]["batch_size"] = 256
    if overrides.get("dt_input") is not None:
        labels = config["dataset"]["input_labels"]
        labels = [label for label in labels if label != "dt"]
        if overrides["dt_input"]:
            labels.append("dt")
        config["dataset"]["input_labels"] = labels
        config["dataset"]["dt_input"] = overrides["dt_input"]
    if overrides.get("experiment_id"):
        config["experiment_id"] = overrides["experiment_id"]
    if overrides.get("dataset_fraction") is not None:
        config.setdefault("sample_efficiency", {})["enabled"] = True
        config["sample_efficiency"]["fraction"] = float(overrides["dataset_fraction"])
    if overrides.get("subset_seed") is not None:
        config.setdefault("sample_efficiency", {})["seed"] = int(overrides["subset_seed"])
    config = _validate_config(config, project_root)
    config = _prepare_training_ablation(config)
    _set_seed(int(config.get("training", {}).get("seed", 42)))

    if config.get("train_ablation", {}).get("enabled", False):
        removed = ", ".join(config["train_ablation"]["removed_expanded_features"])
        print(f"Training-time ablation enabled. Removed input features: {removed}")

    train_loader, val_loader, input_dim, output_dim = _build_dataloaders(config)
    config["dataset"]["input_dim"] = input_dim
    config["dataset"]["input_size"] = input_dim
    config["dataset"]["output_dim"] = output_dim
    config["dataset"]["output_size"] = output_dim

    # Model construction is centralized so train/test/simulators all rebuild
    # exactly the same architecture from the saved YAML.
    network = build_controller_network(config, input_dim, output_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Lightning_Model(network, config).to(device)

    checkpoint_dir = ensure_dir(project_root / "checkpoints")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = config.get("experiment_id") or f"{_default_checkpoint_name(config)}_{timestamp}"
    config["experiment_id"] = _sanitize_name_part(experiment_id)
    config["git_commit"] = _git_commit(project_root)
    checkpoint_name = config["experiment_id"]
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=str(checkpoint_dir),
        filename=checkpoint_name + "_{epoch:02d}_{val_loss:.6f}",
        save_top_k=1,
        mode="min",
    )

    logger = None
    if config["training"].get("logger", False):
        logger = WandbLogger(
            project=config["training"].get("wandb_project", "Autonomous-Quadrotor-Training"),
            name=config.get("experiment_name"),
            log_model=True,
        )

    trainer = L.Trainer(
        max_epochs=int(config["training"]["max_epochs"]),
        callbacks=[checkpoint_callback],
        logger=logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )
    training_started = time.perf_counter()
    trainer.fit(model, train_loader, val_loader)
    training_wall_seconds = time.perf_counter() - training_started

    best_ckpt = Path(checkpoint_callback.best_model_path)
    if not best_ckpt.exists():
        raise RuntimeError("Training finished without producing a checkpoint.")

    best_epoch_match = re.search(r"epoch=(\d+)", best_ckpt.name)
    config["training_metadata"] = {
        "wall_seconds": float(training_wall_seconds),
        "best_epoch": int(best_epoch_match.group(1)) if best_epoch_match else None,
        "best_validation_loss": (
            float(checkpoint_callback.best_model_score.detach().cpu())
            if checkpoint_callback.best_model_score is not None else None
        ),
        "initialization_source": config.get("transfer", {}).get("initialization_source", "scratch"),
        "fine_tuning_epochs": config.get("transfer", {}).get("fine_tuning_epochs"),
        "sample_efficiency": config.get("sample_efficiency", {}),
    }
    configs_dir = ensure_dir(project_root / "configs")
    # Export the resolved config next to the checkpoint stem so evaluation only
    # needs a single model name.
    save_yaml(configs_dir / f"{best_ckpt.stem}.yaml", config)
    _append_experiment_log(project_root, {
        "experiment_id": config["experiment_id"],
        "git_commit": config["git_commit"],
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": config["training"].get("seed"),
        "task": "BC",
        "training_method": "behavioural_cloning",
        "architecture": config["model"].get("type"),
        "architecture_config": config["model"],
        "optimizer": "Adam",
        "learning_rate": config["training"].get("lr"),
        "dataset": config["dataset_metadata"],
        "train_tau": config["dataset_metadata"]["train"].get("tau"),
        "dt_input": config["dataset"].get("dt_input"),
        "with_delay": config["dataset"].get("with_delay", False),
        "delay_steps": config["dataset"].get("delay_steps", 0),
        "frontend": "conv" if config.get("conv_block", {}).get("value") else "none",
        "observation_configuration": config["dataset"].get("input_labels"),
        "training_steps_or_epochs": config["training"].get("max_epochs"),
        "training_wall_seconds": training_wall_seconds,
        "best_epoch": config["training_metadata"]["best_epoch"],
        "best_validation_loss": config["training_metadata"]["best_validation_loss"],
        "initialization_source": config["training_metadata"]["initialization_source"],
        "sample_efficiency": config.get("sample_efficiency", {}),
        "checkpoint": str(best_ckpt.resolve()),
    })
    print(f"Best checkpoint saved at: {best_ckpt}")
    print(f"Configuration saved to: {configs_dir / f'{best_ckpt.stem}.yaml'}")
    return best_ckpt


def parse_args(cli_args: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train controller from YAML config.")
    default_root = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path, default=default_root / "train_config.yaml")
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--validate-only", action="store_true", help="Validate config and dataset metadata only.")
    parser.add_argument("--model", choices=["mlp", "simplernn", "gru", "lstm", "ctrnn", "cfc", "ltc", "ncp"], help="Override model.type.")
    parser.add_argument("--dt-input", choices=["yes", "no"], help="Include dt as CfC/LTC timespan input.")
    parser.add_argument("--dataset-fraction", type=float, help="Select a deterministic fraction of complete training trajectories.")
    parser.add_argument("--subset-seed", type=int, help="Seed for complete-trajectory sample-efficiency selection.")
    parser.add_argument("--experiment-id", help="Unique run identifier (a UTC suffix is used by default).")
    return parser.parse_args(cli_args)


def main(cli_args: Iterable[str] | None = None) -> Path:
    args = parse_args(cli_args)
    overrides = {
        "model": args.model,
        "dt_input": None if args.dt_input is None else args.dt_input == "yes",
        "experiment_id": args.experiment_id,
        "dataset_fraction": args.dataset_fraction,
        "subset_seed": args.subset_seed,
    }
    if args.validate_only:
        # Validation shares the same override path as training but stops before
        # allocating the full trajectory arrays.
        config = load_yaml(args.config)
        if overrides["dt_input"] is not None:
            labels = [label for label in config["dataset"]["input_labels"] if label != "dt"]
            if overrides["dt_input"]:
                labels.append("dt")
            config["dataset"]["input_labels"] = labels
            config["dataset"]["dt_input"] = overrides["dt_input"]
        config = _validate_config(config, args.project_root.resolve())
        print(json.dumps(config["dataset_metadata"], indent=2, sort_keys=True))
        return args.config
    return train_controller(args.config, args.project_root.resolve(), overrides=overrides)


if __name__ == "__main__":
    main()
