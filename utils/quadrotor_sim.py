#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared quadrotor simulation helpers for controller rollouts.

This module centralizes the repeated simulation logic that used to live in
multiple standalone scripts: state transforms, continuous-time dynamics,
discretization schemes, checkpoint-backed model loading, and closed-loop rollout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import dataset_dims, resolve_checkpoint
from .data import get_norm_vectors
from .model_builder import build_controller_network
from .lightning import Lightning_Model
try:
    # Entry points in this repository normally add the BC project directory to
    # sys.path, making ``rl`` a top-level package.
    from rl.utils.dynamics_models import (
        dynamics as selected_dynamics,
        get_dynamics_info,
        set_dynamics_model,
    )
except ImportError:  # Package-style import fallback.
    from ..rl.utils.dynamics_models import (
        dynamics as selected_dynamics,
        get_dynamics_info,
        set_dynamics_model,
    )


_DYNAMICS_ALIASES = {
    "bebop1": "quadrotor_sim_original",
    "bebop2": "quadrotor_sim_matlab",
    "bebop2_quadrotor_sim_matlab": "quadrotor_sim_matlab",
    "corrected_bebop2_matlab": "quadrotor_sim_matlab",
    "quadrotor_sim": "quadrotor_sim_original",
    "quadrotor_sim_original": "quadrotor_sim_original",
    "quadrotor_sim_matlab": "quadrotor_sim_matlab",
}
_DATASET_CONSTANT_TO_MODULE = {
    "g": "G",
    "mass": "MASS",
    "Ixx": "IXX",
    "Iyy": "IYY",
    "Izz": "IZZ",
    "tau": "TAU",
    "omega_min": "OMEGA_MIN",
    "omega_max": "OMEGA_MAX",
    "rho": "RHO",
    "rotor_radius": "R",
    "arm_l": "L",
    "arm_b": "B",
}
_configured_dynamics: dict[str, object] | None = None


STATE_LABELS = [
    "dx", "dy", "dz",
    "vx", "vy", "vz",
    "phi", "theta", "psi",
    "p", "q", "r",
    "Mx_ext", "My_ext", "Mz_ext",
    "omega1", "omega2", "omega3", "omega4",
]
STATE_INDEX = {label: idx for idx, label in enumerate(STATE_LABELS)}
LABEL_ALIASES = {"Mx": "Mx_ext", "My": "My_ext", "Mz": "Mz_ext"}


def input_labels_without_time(input_labels: list[str]) -> list[str]:
    """Drop explicit time features when building simulator state vectors."""
    return [label for label in input_labels if label not in {"t", "dt"}]


def rotation_body_to_world(phi: float, theta: float, psi: float) -> np.ndarray:
    """Build the body-to-world rotation matrix from Euler angles."""
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(phi), -np.sin(phi)], [0.0, np.sin(phi), np.cos(phi)]])
    ry = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]])
    rz = np.array([[np.cos(psi), -np.sin(psi), 0.0], [np.sin(psi), np.cos(psi), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def world_to_body_state(state_world: np.ndarray) -> np.ndarray:
    """Convert position/velocity entries of a world-frame state into body frame."""
    state_world = np.asarray(state_world, dtype=np.float64).copy()
    x, y, z, vx, vy, vz, phi, theta, psi = state_world[:9]
    rotation = rotation_body_to_world(phi, theta, psi)
    state_world[0:3] = -rotation.T @ np.array([x, y, z])
    state_world[3:6] = rotation.T @ np.array([vx, vy, vz])
    return state_world


def body_to_world_state(state_body: np.ndarray) -> np.ndarray:
    """Convert position/velocity entries of a body-frame state back to world frame."""
    state_body = np.asarray(state_body, dtype=np.float64).copy()
    dx, dy, dz, vx, vy, vz, phi, theta, psi = state_body[:9]
    rotation = rotation_body_to_world(phi, theta, psi)
    state_body[0:3] = -rotation @ np.array([dx, dy, dz])
    state_body[3:6] = rotation @ np.array([vx, vy, vz])
    return state_body


def body_to_world_trajectory(states_body: np.ndarray) -> np.ndarray:
    return np.asarray([body_to_world_state(state) for state in states_body], dtype=np.float64)


def dynamics(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Evaluate the continuous-time quadrotor dynamics for one state/action pair."""
    return selected_dynamics(state, action)


def _scalar_dataset_metadata(dataset_path: Path) -> dict[str, object]:
    """Load only scalar simulator metadata from a dataset archive."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dynamics metadata dataset not found: {dataset_path}")
    wanted = {"dynamics_model", "rotor_yaw_sign", *_DATASET_CONSTANT_TO_MODULE}
    metadata: dict[str, object] = {}
    with np.load(dataset_path, allow_pickle=False) as dataset:
        for key in wanted.intersection(dataset.files):
            value = np.asarray(dataset[key])
            if value.size != 1:
                continue
            scalar = value.item()
            if isinstance(scalar, bytes):
                scalar = scalar.decode()
            metadata[key] = scalar
    return metadata


def _metadata_dataset_path(config: dict, project_root: str | Path) -> Path:
    dataset_cfg = config.get("dataset", {})
    path = dataset_cfg.get("normalization_dataset_path", dataset_cfg.get("train_path"))
    if path is None:
        raise KeyError(
            "A normalization_dataset_path or train_path is required to select simulator dynamics."
        )
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (Path(project_root) / candidate).resolve()


def configure_dynamics_from_config(config: dict, project_root: str | Path) -> dict[str, object]:
    """Select and validate Bebop dynamics using the saved training dataset.

    The dataset's ``dynamics_model`` field is authoritative when present.
    Older Bebop 1 datasets do not contain that field, so their saved
    ``dataset.bebop_model`` value is used as the compatibility fallback.
    """
    global _configured_dynamics
    dataset_path = _metadata_dataset_path(config, project_root)
    dataset_metadata = _scalar_dataset_metadata(dataset_path)
    dataset_cfg = config.get("dataset", {})
    declared = str(dataset_metadata.get("dynamics_model", "")).strip()
    fallback = str(dataset_cfg.get("bebop_model", "bebop1")).strip().lower()
    selector = declared or fallback
    model_name = _DYNAMICS_ALIASES.get(selector)
    if model_name is None:
        valid = ", ".join(sorted(_DYNAMICS_ALIASES))
        raise ValueError(
            f"Unsupported dataset dynamics selector '{selector}' from {dataset_path}. "
            f"Known selectors: {valid}"
        )

    module = set_dynamics_model(model_name)
    if "tau" in dataset_metadata and hasattr(module, "set_motor_tau"):
        module.set_motor_tau(float(dataset_metadata["tau"]))
    if "rotor_yaw_sign" in dataset_metadata and hasattr(module, "set_rotor_yaw_sign"):
        module.set_rotor_yaw_sign(float(dataset_metadata["rotor_yaw_sign"]))

    validated_constants: dict[str, float] = {}
    for dataset_key, module_key in _DATASET_CONSTANT_TO_MODULE.items():
        if dataset_key not in dataset_metadata or not hasattr(module, module_key):
            continue
        expected = float(dataset_metadata[dataset_key])
        actual = float(getattr(module, module_key))
        if not np.isclose(actual, expected, rtol=1e-7, atol=1e-12):
            raise ValueError(
                f"Dynamics constant mismatch for {dataset_key}: dataset {dataset_path} "
                f"contains {expected}, but {model_name}.{module_key} is {actual}."
            )
        validated_constants[dataset_key] = actual

    info = get_dynamics_info()
    _configured_dynamics = {
        "model": info.name,
        "description": info.description,
        "selection_source": "dataset.dynamics_model" if declared else "config.dataset.bebop_model",
        "declared_dynamics_model": declared or None,
        "dataset_path": str(dataset_path),
        "actuator_tau": float(info.tau),
        "rotor_yaw_sign": (
            float(dataset_metadata["rotor_yaw_sign"])
            if "rotor_yaw_sign" in dataset_metadata else None
        ),
        "validated_constants": validated_constants,
    }
    return dict(_configured_dynamics)


def configured_dynamics_metadata() -> dict[str, object]:
    """Describe the active simulator dynamics for result metadata."""
    if _configured_dynamics is not None:
        return dict(_configured_dynamics)
    info = get_dynamics_info()
    return {
        "model": info.name,
        "description": info.description,
        "selection_source": "default",
        "declared_dynamics_model": None,
        "dataset_path": None,
        "actuator_tau": float(info.tau),
        "rotor_yaw_sign": None,
        "validated_constants": {},
    }


def integrate_state(method: str,
                    state: np.ndarray,
                    action: np.ndarray,
                    dt: float,
                    prev_deriv: np.ndarray | None = None,
                    implicit_iters: int = 5,
                    derivative_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                    ) -> tuple[np.ndarray, np.ndarray]:
    # Each simulator script can choose the integrator through YAML without
    # having to duplicate the discretization implementation.
    method = method.lower()
    derivative = dynamics if derivative_fn is None else derivative_fn
    deriv = derivative(state, action)

    if method in {"explicit", "euler"}:
        return state + dt * deriv, deriv

    if method == "rk4":
        k1 = deriv
        k2 = derivative(state + 0.5 * dt * k1, action)
        k3 = derivative(state + 0.5 * dt * k2, action)
        k4 = derivative(state + dt * k3, action)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), deriv

    if method == "adams-bashforth":
        if prev_deriv is None:
            return state + dt * deriv, deriv
        return state + dt * (1.5 * deriv - 0.5 * prev_deriv), deriv

    if method == "adams-moulton":
        if prev_deriv is None:
            return state + dt * deriv, deriv
        predictor = state + dt * (1.5 * deriv - 0.5 * prev_deriv)
        return state + 0.5 * dt * (derivative(predictor, action) + deriv), deriv

    if method == "implicit":
        next_state = state.copy()
        for _ in range(max(1, int(implicit_iters))):
            next_state = state + dt * derivative(next_state, action)
        return next_state, deriv

    raise ValueError(
        f"Unsupported integration method '{method}'. "
        "Choose from explicit, euler, rk4, adams-bashforth, adams-moulton, implicit."
    )


def build_input_vector(state: np.ndarray, input_labels: list[str]) -> np.ndarray:
    """Project a full simulator state vector down to the configured model inputs."""
    values: list[float] = []
    for label in input_labels:
        resolved = LABEL_ALIASES.get(label, label)
        if resolved == "omega":
            values.extend(state[STATE_INDEX[f"omega{i}"]] for i in range(1, 5))
        elif resolved == "distance_error":
            values.append(float(np.linalg.norm(state[0:3])))
        elif resolved == "attitude_error":
            values.append(float(np.linalg.norm(state[6:9])))
        else:
            if resolved not in STATE_INDEX:
                raise ValueError(f"Unsupported simulation input label '{label}'.")
            values.append(float(state[STATE_INDEX[resolved]]))
    return np.asarray(values, dtype=np.float64)


def state_from_input_features(values: np.ndarray, input_labels: list[str]) -> np.ndarray:
    """
    Reconstruct the 19-state body-frame vector from dataset features.

    Missing state entries are left at zero, which keeps the helper usable for
    ablated or reduced-feature models while still allowing the simulator to run.
    """
    state = np.zeros(len(STATE_LABELS), dtype=np.float64)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    cursor = 0
    for label in input_labels:
        resolved = LABEL_ALIASES.get(label, label)
        if resolved in {"distance_error", "attitude_error"}:
            cursor += 1
            continue
        if resolved == "omega":
            state[STATE_INDEX["omega1"]:STATE_INDEX["omega4"] + 1] = values[cursor:cursor + 4]
            cursor += 4
            continue
        if resolved in STATE_INDEX:
            state[STATE_INDEX[resolved]] = values[cursor]
        cursor += 1
    return state


def normalize_input(values: np.ndarray,
                    input_labels: list[str],
                    normalization_dataset_path: str | None = None) -> np.ndarray:
    """Normalize simulator inputs with the same bounds used for training data."""
    global_min, global_max = get_norm_vectors(
        input_labels,
        dataset_path=normalization_dataset_path,
    )
    global_min = global_min.reshape(-1)
    global_max = global_max.reshape(-1)
    return (values - global_min) / (global_max - global_min + 1e-10)


def build_normalized_window(state: np.ndarray,
                            input_labels: list[str],
                            seq_len: int,
                            normalization_dataset_path: str | None = None) -> np.ndarray:
    """Create the initial normalized history window for sequence models."""
    obs = normalize_input(
        build_input_vector(state, input_labels), input_labels, normalization_dataset_path
    )
    return np.repeat(obs[np.newaxis, :], repeats=max(1, seq_len), axis=0)


def update_observation_window(window: np.ndarray,
                              state: np.ndarray,
                              input_labels: list[str],
                              seq_len: int,
                              normalization_dataset_path: str | None = None) -> np.ndarray:
    """Append a newly simulated state to the rolling observation history."""
    new_obs = normalize_input(
        build_input_vector(state, input_labels), input_labels, normalization_dataset_path
    )
    if seq_len <= 1:
        return new_obs[np.newaxis, :]
    return np.concatenate([window[-(seq_len - 1):], new_obs[np.newaxis, :]], axis=0)


def make_model_observation(window: np.ndarray, use_sequencing: bool, device: torch.device) -> torch.Tensor:
    """Convert a NumPy history window into the tensor layout expected by the model."""
    if use_sequencing:
        obs = window[np.newaxis, np.newaxis, :, :]
    else:
        obs = window[-1:, :][np.newaxis, :, :]
    return torch.tensor(obs, dtype=torch.float32, device=device)


def build_lightning_model(config_model: dict, checkpoint_path: str | None, project_root, device: torch.device):
    """Rebuild a controller and optionally load its checkpoint weights."""
    configure_dynamics_from_config(config_model, project_root)
    input_dim, output_dim = dataset_dims(config_model)
    network = build_controller_network(config_model, input_dim, output_dim)
    model = Lightning_Model(network, config_model)
    if checkpoint_path is not None:
        ckpt = resolve_checkpoint(checkpoint_path, project_root)
        state_dict = torch.load(ckpt, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def rollout_controller(model,
                       initial_state: np.ndarray,
                       input_labels: list[str],
                       dt: float,
                       horizon_steps: int,
                       device: torch.device,
                       use_sequencing: bool,
                       seq_len: int,
                       initial_window: np.ndarray | None = None,
                       force_timespans: bool = False,
                       integration_method: str = "explicit",
                       implicit_iters: int = 5,
                       normalization_dataset_path: str | None = None,
                       stop_fn: Callable[[np.ndarray, int], bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
    # The rollout helper is shared by all simulator entrypoints so recurrent
    # state handling and observation-window updates stay identical everywhere.
    model_config = getattr(model, "config", {})
    if model_config:
        configure_dynamics_from_config(model_config, Path(__file__).resolve().parents[1])
    base_labels = input_labels_without_time(input_labels)
    state = np.asarray(initial_state, dtype=np.float64).copy()
    window = (
        np.array(initial_window, copy=True)
        if initial_window is not None
        else build_normalized_window(
            state, base_labels, seq_len, normalization_dataset_path
        )
    )
    dt_tensor = None
    if force_timespans or getattr(model, "with_time", False):
        dt_tensor = torch.tensor(dt, dtype=torch.float32, device=device).reshape(1, 1, 1)

    hx = None
    prev_deriv = None
    states = [state.copy()]
    actions = []

    for step_idx in range(int(horizon_steps)):
        obs_tensor = make_model_observation(window, use_sequencing=use_sequencing, device=device)
        with torch.no_grad():
            output = model(obs_tensor, hx=hx, timespans=dt_tensor)
            prediction, hx = output if isinstance(output, tuple) else (output, None)
        action = torch.clamp(prediction, min=0.0, max=1.0).squeeze(0).squeeze(0).cpu().numpy()
        state, prev_deriv = integrate_state(
            integration_method,
            state,
            action,
            dt,
            prev_deriv=prev_deriv,
            implicit_iters=implicit_iters,
        )
        states.append(state.copy())
        actions.append(action)
        if stop_fn is not None and stop_fn(state, step_idx + 1):
            break
        window = update_observation_window(
            window, state, base_labels, seq_len, normalization_dataset_path
        )

    return np.asarray(states), np.asarray(actions)


def generate_starting_conditions(n_conditions: int, seed: int = 42) -> np.ndarray:
    """Sample randomized but physically plausible landing start conditions."""
    dynamics_info = get_dynamics_info()
    rng = np.random.default_rng(seed)
    starts = np.zeros((n_conditions, 19), dtype=np.float64)
    starts[:, 0:2] = rng.choice([-1, 1], size=(n_conditions, 2)) * rng.uniform(1.0, 5.0, size=(n_conditions, 2))
    starts[:, 2] = rng.uniform(-1.0, 1.0, size=n_conditions)
    starts[:, 3:6] = rng.uniform(-0.5, 0.5, size=(n_conditions, 3))
    starts[:, 6:8] = rng.uniform(-2.0 * np.pi / 9.0, 2.0 * np.pi / 9.0, size=(n_conditions, 2))
    starts[:, 8] = rng.uniform(-np.pi, np.pi, size=n_conditions)
    starts[:, 9:12] = rng.uniform(-1.0, 1.0, size=(n_conditions, 3))
    starts[:, 12:15] = rng.uniform(-0.01, 0.01, size=(n_conditions, 3))
    starts[:, 15:19] = dynamics_info.omega_mid
    return starts
