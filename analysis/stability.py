"""Exploratory local stability diagnostics around a verified hover state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import torch

from utils.quadrotor_sim import (
    build_input_vector,
    input_labels_without_time,
    integrate_state,
    make_model_observation,
    normalize_input,
)

from .models import flatten_hidden_tensor, model_output_and_hidden, unflatten_hidden


def equilibrium_diagnostics(
    states: np.ndarray,
    actions: np.ndarray,
    hidden: np.ndarray | None,
    times: np.ndarray,
    tail_seconds: float = 0.5,
    max_physical_drift_rate: float = 0.1,
    max_hidden_drift_rate: float = 0.1,
    max_action_std: float = 0.02,
) -> dict[str, Any]:
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    start = int(np.searchsorted(times, max(times[-1] - tail_seconds, times[0])))
    state_tail = states[start:]
    duration = max(times[-1] - times[start], 1e-12)
    physical_drift = float(np.linalg.norm(state_tail[-1, :12] - state_tail[0, :12]) / duration)
    position_radius = float(np.max(np.linalg.norm(state_tail[:, :3] - np.mean(state_tail[:, :3], axis=0), axis=1)))
    velocity_rms = float(np.sqrt(np.mean(np.square(state_tail[:, 3:6]))))
    angular_rate_rms = float(np.sqrt(np.mean(np.square(state_tail[:, 9:12]))))
    action_tail = actions[min(start, len(actions)):]
    action_std = float(np.max(np.std(action_tail, axis=0))) if action_tail.size else float("nan")
    hidden_drift = None
    if hidden is not None and len(hidden) > start:
        hidden_tail = hidden[start:]
        hidden_drift = float(np.linalg.norm(hidden_tail[-1] - hidden_tail[0]) / duration)
    stationary = (
        physical_drift <= max_physical_drift_rate
        and (hidden_drift is None or hidden_drift <= max_hidden_drift_rate)
        and np.isfinite(action_std) and action_std <= max_action_std
    )
    return {
        "tail_seconds": float(tail_seconds),
        "physical_state_drift_rate": physical_drift,
        "recurrent_state_drift_rate": hidden_drift,
        "max_per_motor_action_std": action_std,
        "position_oscillation_radius": position_radius,
        "velocity_rms": velocity_rms,
        "angular_rate_rms": angular_rate_rms,
        "approximately_stationary": bool(stationary),
        "thresholds": {
            "max_physical_drift_rate": max_physical_drift_rate,
            "max_hidden_drift_rate": max_hidden_drift_rate,
            "max_action_std": max_action_std,
        },
    }


@dataclass
class AugmentedMapContext:
    model: torch.nn.Module
    config: dict[str, Any]
    device: torch.device
    normalization_dataset_path: str | None
    hidden_component_sizes: list[int]
    sequence_length: int
    integration_method: str
    implicit_iterations: int
    actual_dt: float
    model_dt: float

    @property
    def observation_features(self) -> int:
        labels = input_labels_without_time(self.config["dataset"]["input_labels"])
        return len(build_input_vector(np.zeros(19), labels))

    @property
    def hidden_size(self) -> int:
        return sum(self.hidden_component_sizes)

    @property
    def history_size(self) -> int:
        return max(0, self.sequence_length - 1) * self.observation_features


def pack_augmented_state(
    physical_state: np.ndarray,
    incoming_hidden: np.ndarray | None,
    model_input_window: np.ndarray,
) -> np.ndarray:
    history = np.asarray(model_input_window, dtype=np.float64)[:-1].reshape(-1)
    hidden = np.empty(0) if incoming_hidden is None else np.asarray(incoming_hidden, dtype=np.float64).reshape(-1)
    return np.concatenate([np.asarray(physical_state, dtype=np.float64).reshape(-1), hidden, history])


def closed_loop_augmented_map(vector: np.ndarray, context: AugmentedMapContext) -> np.ndarray:
    if context.integration_method.lower() in {"adams-bashforth", "adams-moulton"}:
        raise ValueError(
            "Adams integrators require the previous derivative in the augmented state, "
            "which legacy rollout files do not record. Use a memoryless integrator for local stability analysis."
        )
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    physical = vector[:19]
    cursor = 19
    hidden_values = vector[cursor:cursor + context.hidden_size]
    cursor += context.hidden_size
    history = vector[cursor:]
    expected = context.history_size
    if len(history) != expected:
        raise ValueError(f"Expected {expected} history values, got {len(history)}.")
    labels = input_labels_without_time(context.config["dataset"]["input_labels"])
    current = normalize_input(build_input_vector(physical, labels), labels, context.normalization_dataset_path)
    if context.sequence_length > 1:
        window = np.concatenate([
            history.reshape(context.sequence_length - 1, context.observation_features),
            current[None, :],
        ])
    else:
        window = current[None, :]
    use_sequencing = bool(context.config.get("sequencing", {}).get("value", False))
    model_input = make_model_observation(window, use_sequencing, context.device)
    hidden = (
        unflatten_hidden(hidden_values, context.hidden_component_sizes, context.device, model=context.model)
        if context.hidden_size else None
    )
    timespan = (
        torch.tensor(context.model_dt, dtype=torch.float32, device=context.device).reshape(1, 1, 1)
        if getattr(context.model, "with_time", False) else None
    )
    with torch.inference_mode():
        prediction, next_hidden = model_output_and_hidden(context.model(model_input, hx=hidden, timespans=timespan))
    action = torch.clamp(prediction, 0.0, 1.0).reshape(-1, prediction.shape[-1])[-1].cpu().numpy()
    next_physical, _ = integrate_state(
        context.integration_method, physical, action, context.actual_dt,
        prev_deriv=None, implicit_iters=context.implicit_iterations,
    )
    if context.hidden_size:
        next_hidden_values = flatten_hidden_tensor(next_hidden).detach().cpu().numpy()
    else:
        next_hidden_values = np.empty(0)
    next_history = window[1:].reshape(-1) if context.sequence_length > 1 else np.empty(0)
    return np.concatenate([next_physical, next_hidden_values, next_history])


def central_difference_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    relative_epsilon: float = 1e-5,
) -> tuple[np.ndarray, dict[str, float]]:
    point = np.asarray(point, dtype=np.float64).reshape(-1)
    baseline = np.asarray(function(point), dtype=np.float64).reshape(-1)
    if len(baseline) != len(point):
        raise ValueError("Closed-loop map must preserve augmented-state dimension.")
    epsilons = relative_epsilon * np.maximum(1.0, np.abs(point))
    jacobian = np.empty((len(point), len(point)), dtype=np.float64)
    symmetry_residuals = []
    for column, epsilon in enumerate(epsilons):
        plus = point.copy()
        minus = point.copy()
        plus[column] += epsilon
        minus[column] -= epsilon
        f_plus = np.asarray(function(plus), dtype=np.float64)
        f_minus = np.asarray(function(minus), dtype=np.float64)
        jacobian[:, column] = (f_plus - f_minus) / (2.0 * epsilon)
        symmetry_residuals.append(float(np.linalg.norm(f_plus + f_minus - 2.0 * baseline)))
    return jacobian, {
        "relative_epsilon": float(relative_epsilon),
        "minimum_absolute_epsilon": float(epsilons.min()),
        "maximum_absolute_epsilon": float(epsilons.max()),
        "maximum_central_symmetry_residual": float(max(symmetry_residuals, default=0.0)),
    }


def jacobian_spectrum(jacobian: np.ndarray) -> dict[str, Any]:
    eigenvalues = np.linalg.eigvals(np.asarray(jacobian, dtype=np.float64))
    return {
        "eigenvalues": eigenvalues,
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "locally_contracting_linearization": bool(np.max(np.abs(eigenvalues)) < 1.0),
        "interpretation": "Local evidence for this sampled discrete augmented-state linearization only; not a global nonlinear stability proof.",
    }


def recurrent_state_jacobian(
    model: torch.nn.Module,
    model_input_window: np.ndarray,
    hidden_values: np.ndarray,
    hidden_component_sizes: list[int],
    dt: float,
    use_sequencing: bool,
    device: torch.device,
) -> np.ndarray:
    window = np.asarray(model_input_window, dtype=np.float32)
    data = window[None, None, :, :] if use_sequencing else window[-1:, :][None, :, :]
    model_input = torch.tensor(data, dtype=torch.float32, device=device)
    sizes = list(hidden_component_sizes)

    def transition(vector: torch.Tensor) -> torch.Tensor:
        components = []
        cursor = 0
        simple_rnn = str(getattr(model, "config", {}).get("model", {}).get("type", "")).lower() == "simplernn"
        for component_index, size in enumerate(sizes):
            shape = (1, 1, size) if simple_rnn and component_index == 0 else (1, size)
            components.append(vector[cursor:cursor + size].reshape(*shape))
            cursor += size
        hidden = components[0] if len(components) == 1 else tuple(components)
        timespan = (
            torch.tensor(dt, dtype=torch.float32, device=device).reshape(1, 1, 1)
            if getattr(model, "with_time", False) else None
        )
        _, next_hidden = model_output_and_hidden(model(model_input, hx=hidden, timespans=timespan))
        return flatten_hidden_tensor(next_hidden)

    point = torch.tensor(hidden_values, dtype=torch.float32, device=device, requires_grad=True)
    return torch.autograd.functional.jacobian(transition, point).detach().cpu().numpy()


def finite_time_contraction(jacobians: Iterable[np.ndarray]) -> dict[str, float]:
    matrices = [np.asarray(matrix, dtype=np.float64) for matrix in jacobians]
    if not matrices:
        raise ValueError("At least one Jacobian is required.")
    product = np.eye(matrices[0].shape[0])
    for matrix in matrices:
        product = matrix @ product
    spectral_norm = float(np.linalg.norm(product, ord=2))
    return {
        "window_steps": len(matrices),
        "product_spectral_norm": spectral_norm,
        "per_step_effective_rate": float(spectral_norm ** (1.0 / len(matrices))),
    }


def common_quadratic_lyapunov(jacobians: Iterable[np.ndarray], margin: float = 1e-6) -> dict[str, Any]:
    """Optional certificate for only the supplied local linear model family."""
    try:
        import cvxpy as cp
    except ImportError:
        return {"status": "skipped", "reason": "cvxpy is not installed"}
    matrices = [np.asarray(matrix, dtype=np.float64) for matrix in jacobians]
    if not matrices:
        return {"status": "skipped", "reason": "no local Jacobians supplied"}
    dimension = matrices[0].shape[0]
    p = cp.Variable((dimension, dimension), symmetric=True)
    constraints = [p >> margin * np.eye(dimension)]
    constraints.extend(matrix.T @ p @ matrix - p << -margin * np.eye(dimension) for matrix in matrices)
    problem = cp.Problem(cp.Minimize(cp.trace(p)), constraints)
    try:
        problem.solve()
    except Exception as exc:
        return {"status": "solver_error", "reason": str(exc)}
    return {
        "status": str(problem.status),
        "feasible": problem.status in {"optimal", "optimal_inaccurate"},
        "scope": "certificate applies only to the supplied local discrete linear models; infeasibility does not prove nonlinear instability",
    }
