"""Pure numerical metrics for open- and closed-loop BC evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class HoverCriteria:
    """Evaluation-only fixed-hover criterion.

    The default position, velocity, and roll/pitch tolerances are copied from
    ``simulator_config.yaml``.  The old simulator stopped at first entry; the
    dwell time is new, explicit, and configurable.  Yaw is intentionally not
    part of the criterion because the existing task does not constrain it.
    """

    position_tolerance: float = 0.25
    velocity_tolerance: float = 0.25
    attitude_tolerance: float | None = 0.3
    angular_rate_tolerance: float | None = None
    dwell_time: float = 0.5
    target_position: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_2d(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array, got {array.shape}.")
    return array


def mse(prediction: np.ndarray, target: np.ndarray, axis=None) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}.")
    return np.mean(np.square(prediction - target), axis=axis)


def rmse(prediction: np.ndarray, target: np.ndarray, axis=None) -> np.ndarray:
    return np.sqrt(mse(prediction, target, axis=axis))


def mae(prediction: np.ndarray, target: np.ndarray, axis=None) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}.")
    return np.mean(np.abs(prediction - target), axis=axis)


def vector_norm(values: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.linalg.norm(np.asarray(values, dtype=np.float64), axis=axis)


def position_error(states: np.ndarray, target_position=(0.0, 0.0, 0.0)) -> np.ndarray:
    states = _as_2d(states, "states")
    target = np.asarray(target_position, dtype=np.float64).reshape(1, 3)
    return vector_norm(states[:, 0:3] - target, axis=1)


def velocity_magnitude(states: np.ndarray) -> np.ndarray:
    states = _as_2d(states, "states")
    return vector_norm(states[:, 3:6], axis=1)


def attitude_magnitude(states: np.ndarray) -> np.ndarray:
    """Roll/pitch magnitude; yaw is deliberately excluded."""
    states = _as_2d(states, "states")
    return vector_norm(states[:, 6:8], axis=1)


def angular_rate_magnitude(states: np.ndarray) -> np.ndarray:
    states = _as_2d(states, "states")
    return vector_norm(states[:, 9:12], axis=1)


def hover_mask(states: np.ndarray, criteria: HoverCriteria) -> np.ndarray:
    states = _as_2d(states, "states")
    mask = (
        (position_error(states, criteria.target_position) < criteria.position_tolerance)
        & (velocity_magnitude(states) < criteria.velocity_tolerance)
    )
    if criteria.attitude_tolerance is not None:
        mask &= attitude_magnitude(states) < criteria.attitude_tolerance
    if criteria.angular_rate_tolerance is not None:
        mask &= angular_rate_magnitude(states) < criteria.angular_rate_tolerance
    mask &= np.all(np.isfinite(states[:, :12]), axis=1)
    return mask


def first_true_index(mask: np.ndarray) -> int | None:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(indices[0]) if indices.size else None


def settling_index(mask: np.ndarray, dt: float, dwell_time: float) -> int | None:
    """First entry index beginning a contiguous in-band dwell interval.

    A zero dwell time reproduces first-entry semantics.  For a positive dwell,
    both endpoints are samples, so ``ceil(dwell_time / dt) + 1`` in-band state
    samples are required.
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if dwell_time < 0:
        raise ValueError("dwell_time cannot be negative.")
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if mask.size == 0:
        return None
    required = 1 if dwell_time == 0 else int(np.ceil(dwell_time / dt)) + 1
    run_start = 0
    run_length = 0
    for index, value in enumerate(mask):
        if value:
            if run_length == 0:
                run_start = index
            run_length += 1
            if run_length >= required:
                return int(run_start)
        else:
            run_length = 0
    return None


def settling_time(mask: np.ndarray, dt: float, dwell_time: float) -> float | None:
    index = settling_index(mask, dt=dt, dwell_time=dwell_time)
    return None if index is None else float(index * dt)


def settling_index_at_times(mask: np.ndarray, times: np.ndarray, dwell_time: float) -> int | None:
    """First dwell interval using physical timestamps (supports jittered dt)."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if mask.shape != times.shape:
        raise ValueError("mask and times must have the same shape.")
    if dwell_time < 0 or np.any(np.diff(times) < 0):
        raise ValueError("dwell_time must be non-negative and times monotonic.")
    run_start: int | None = None
    for index, value in enumerate(mask):
        if value:
            run_start = index if run_start is None else run_start
            if times[index] - times[run_start] + 1e-12 >= dwell_time:
                return run_start
        else:
            run_start = None
    return None


def rms_action(actions: np.ndarray) -> float:
    actions = _as_2d(actions, "actions")
    return float(np.sqrt(np.mean(np.sum(np.square(actions), axis=1)))) if actions.size else float("nan")


def rms_action_delta(actions: np.ndarray) -> float:
    actions = _as_2d(actions, "actions")
    return rms_action(np.diff(actions, axis=0)) if len(actions) >= 2 else float("nan")


def rms_action_jerk(actions: np.ndarray) -> float:
    actions = _as_2d(actions, "actions")
    return rms_action(np.diff(actions, n=2, axis=0)) if len(actions) >= 3 else float("nan")


def _rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else float("nan")


def _mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values)) if values.size else float("nan")


def _phase_action_metrics(actions: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"control_effort_{prefix}": rms_action(actions),
        f"smoothness_{prefix}": rms_action_delta(actions),
        f"jerk_{prefix}": rms_action_jerk(actions),
    }


def classify_failure(
    states: np.ndarray,
    hover_region: np.ndarray,
    near_region: np.ndarray | None,
    success: bool,
) -> str:
    """Use only failure evidence the current simulator actually exposes."""
    if success:
        return "success"
    if not np.all(np.isfinite(states)):
        return "numerical_failure"
    if np.any(hover_region) or (near_region is not None and np.any(near_region)):
        return "reached_neighborhood_not_stabilized"
    return "never_reached_neighborhood"


def oscillation_metrics(position_errors: np.ndarray, near_mask: np.ndarray) -> dict[str, float | int]:
    position_errors = np.asarray(position_errors, dtype=np.float64).reshape(-1)
    near_idx = first_true_index(near_mask)
    if near_idx is None or position_errors.size - near_idx < 3:
        return {
            "peak_position_error_after_near_entry": float("nan"),
            "position_error_extrema_after_near_entry": 0,
            "near_hover_oscillation_amplitude": float("nan"),
        }
    tail = position_errors[near_idx:]
    differences = np.diff(tail)
    # Ignore machine-noise sign changes using a scale-aware threshold.
    threshold = max(1e-9, 1e-3 * float(np.ptp(tail)))
    signs = np.sign(np.where(np.abs(differences) >= threshold, differences, 0.0))
    nonzero = signs[signs != 0]
    extrema = int(np.sum(nonzero[1:] != nonzero[:-1])) if nonzero.size >= 2 else 0
    return {
        "peak_position_error_after_near_entry": float(np.max(tail)),
        "position_error_extrema_after_near_entry": extrema,
        "near_hover_oscillation_amplitude": float(np.ptp(tail)),
    }


def episode_metrics(
    states_world: np.ndarray,
    actions: np.ndarray,
    dt: float,
    criteria: HoverCriteria,
    near_criteria: HoverCriteria | None = None,
    state_times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute convergence-to-fixed-hover metrics for one rollout."""
    states_world = _as_2d(states_world, "states_world")
    actions = _as_2d(actions, "actions")
    if len(states_world) != len(actions) + 1:
        raise ValueError("states_world must contain exactly one more sample than actions.")

    pos = position_error(states_world, criteria.target_position)
    vel = velocity_magnitude(states_world)
    att = attitude_magnitude(states_world)
    omega = angular_rate_magnitude(states_world)
    region = hover_mask(states_world, criteria)
    near = hover_mask(states_world, near_criteria) if near_criteria is not None else region.copy()
    times = np.arange(len(states_world), dtype=np.float64) * dt if state_times is None else np.asarray(state_times, dtype=np.float64)
    if times.shape != (len(states_world),):
        raise ValueError("state_times must have one timestamp per state sample.")
    first_idx = first_true_index(region)
    settle_idx = settling_index_at_times(region, times, criteria.dwell_time)
    success = settle_idx is not None
    steady_slice = slice(settle_idx, None) if settle_idx is not None else slice(len(states_world), len(states_world))

    metrics: dict[str, Any] = {
        "success": bool(success),
        "failure_reason": classify_failure(states_world, region, near, success),
        "time_to_hover_region": None if first_idx is None else float(times[first_idx]),
        "settling_time": None if settle_idx is None else float(times[settle_idx]),
        "final_position_error": float(pos[-1]),
        "minimum_position_error": float(np.min(pos)),
        "mean_position_error": _mean(pos),
        "rms_position_error": _rms(pos),
        "steady_state_position_error": _mean(pos[steady_slice]),
        "final_abs_x_error": float(abs(states_world[-1, 0] - criteria.target_position[0])),
        "final_abs_y_error": float(abs(states_world[-1, 1] - criteria.target_position[1])),
        "final_abs_z_error": float(abs(states_world[-1, 2] - criteria.target_position[2])),
        "final_velocity_magnitude": float(vel[-1]),
        "mean_velocity_magnitude": _mean(vel),
        "rms_velocity": _rms(vel),
        "steady_state_velocity_magnitude": _mean(vel[steady_slice]),
        "rms_roll": _rms(states_world[:, 6]),
        "rms_pitch": _rms(states_world[:, 7]),
        "final_roll_error": float(abs(states_world[-1, 6])),
        "final_pitch_error": float(abs(states_world[-1, 7])),
        "rms_angular_rate_magnitude": _rms(omega),
        "final_angular_rate_magnitude": float(omega[-1]),
        "maximum_angular_rate_magnitude": float(np.max(omega)),
        "rms_p": _rms(states_world[:, 9]),
        "rms_q": _rms(states_world[:, 10]),
        "rms_r": _rms(states_world[:, 11]),
        "control_effort_rms": rms_action(actions),
        "mec_action_sum_dt": float(np.sum(actions * np.diff(times)[:, None])),
        "action_delta_rms": rms_action_delta(actions),
        "action_jerk_rms": rms_action_jerk(actions),
        "fraction_time_in_hover_region": float(np.mean(region)),
        "fraction_time_in_near_region": float(np.mean(near)),
        "episode_duration": float(times[-1] - times[0]),
        "steps": int(len(actions)),
        "terminated": False,
        "truncated": bool(not success),
    }
    action_boundary = min(settle_idx if settle_idx is not None else len(actions), len(actions))
    metrics.update(_phase_action_metrics(actions[:action_boundary], "transient"))
    metrics.update(_phase_action_metrics(actions[action_boundary:], "hover"))
    metrics.update(oscillation_metrics(pos, near))
    for motor in range(actions.shape[1]):
        metrics[f"motor_{motor + 1}_rms"] = _rms(actions[:, motor])
        metrics[f"motor_{motor + 1}_delta_rms"] = _rms(np.diff(actions[:, motor])) if len(actions) >= 2 else float("nan")
    return metrics


def aggregate_episode_metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"episodes": 0, "success_count": 0, "hover_success_rate": float("nan")}
    success = np.asarray([bool(row["success"]) for row in rows], dtype=bool)
    summary: dict[str, Any] = {
        "episodes": len(rows),
        "success_count": int(success.sum()),
        "hover_success_rate": float(success.mean()),
    }
    numeric_keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float, np.number)) and key not in {"success"}})
    for key in numeric_keys:
        values = np.asarray([row.get(key, np.nan) if row.get(key) is not None else np.nan for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size:
            summary[f"{key}_mean"] = float(finite.mean())
            summary[f"{key}_std"] = float(finite.std(ddof=1)) if finite.size >= 2 else 0.0
    failure_counts: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("failure_reason", "unknown"))
        failure_counts[reason] = failure_counts.get(reason, 0) + 1
    summary["failure_counts"] = failure_counts
    return summary


def degradation(value: float, baseline: float, higher_is_better: bool = False) -> dict[str, float]:
    """Return signed degradation where positive always means worse."""
    direction = -1.0 if higher_is_better else 1.0
    absolute = direction * (float(value) - float(baseline))
    denominator = abs(float(baseline))
    percentage = float("nan") if denominator < 1e-12 else 100.0 * absolute / denominator
    return {"absolute_degradation": absolute, "percentage_degradation": percentage}
