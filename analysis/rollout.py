"""Reusable closed-loop collector for fixed-hover evaluation and stress tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from utils.data import expand_feature_labels
from utils.quadrotor_sim import (
    STATE_LABELS,
    body_to_world_state,
    build_input_vector,
    configure_dynamics_from_config,
    configured_dynamics_metadata,
    generate_starting_conditions,
    get_dynamics_info,
    input_labels_without_time,
    integrate_state,
    make_model_observation,
    normalize_input,
)

from .io import software_metadata, write_result_bundle
from .metrics import (
    HoverCriteria,
    aggregate_episode_metrics,
    episode_metrics,
    hover_mask,
    position_error,
    settling_index_at_times,
)
from .models import architecture_name, flatten_hidden, model_output_and_hidden, ncp_wiring_metadata
from .recurrent_analysis import extract_temporal_quantities
from .statistics import wilson_interval


EVENT_BITS = {
    "episode_start": 1,
    "near_target_entry": 2,
    "hover_region_entry": 4,
    "settling": 8,
    "dropout_onset": 16,
    "dropout_restoration": 32,
    "perturbation_onset": 64,
    "perturbation_recovery": 128,
    "dropout_recovery": 256,
    "failure_onset": 512,
    "memory_reset": 1024,
}


@dataclass(frozen=True)
class ObservationNoise:
    std: float = 0.0
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObservationBias:
    value: float = 0.0
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObservationDropout:
    features: tuple[str, ...] = ()
    mode: str = "zero"  # zero | freeze
    duration: float = 0.0
    onset_time: float | None = None
    trigger: str = "time"  # time | near_target | settled_hover


@dataclass(frozen=True)
class HoverPerturbation:
    position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_impulse: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_rate_impulse: tuple[float, float, float] = (0.0, 0.0, 0.0)
    after_settled_hover: bool = True
    onset_time: float | None = None


@dataclass(frozen=True)
class RolloutOptions:
    dt: float = 0.01
    integration_dt: float | None = None
    duration: float = 4.0
    integration_method: str = "rk4"
    implicit_iterations: int = 1
    model_timespan_mode: str = "matched"  # matched | nominal
    nominal_model_dt: float | None = None
    timing_jitter_std: float = 0.0
    actuator_delay_steps: int = 0
    blank_observation_features: tuple[str, ...] = ()
    dynamics_randomization_factor: float = 0.0
    randomize_aerodynamic_coefficients: bool = True
    memory_reset_interval: int = 0
    observation_bias: ObservationBias = field(default_factory=ObservationBias)
    observation_noise: ObservationNoise = field(default_factory=ObservationNoise)
    observation_dropout: ObservationDropout | None = None
    perturbation: HoverPerturbation | None = None
    record_hidden: bool = False
    record_internal: bool = False
    liquid_freeze: dict[str, Any] | None = None


@dataclass
class RolloutResult:
    states_body: np.ndarray
    states_world: np.ndarray
    actions: np.ndarray
    commanded_actions: np.ndarray
    state_times: np.ndarray
    step_times: np.ndarray
    step_dt: np.ndarray
    observations: np.ndarray
    normalized_observations: np.ndarray
    model_inputs: np.ndarray
    event_codes: np.ndarray
    phase_codes: np.ndarray
    hidden: np.ndarray | None
    hidden_component_sizes: list[int]
    internals: dict[str, np.ndarray]
    internal_definitions: dict[str, str]
    perturbation_index: int | None
    dropout_interval: tuple[float, float] | None
    dynamics_parameters: dict[str, float]
    numerical_failure: bool


def scale_initial_condition(
    state: np.ndarray,
    position_scale: float = 1.0,
    velocity_scale: float = 1.0,
    attitude_scale: float = 1.0,
    angular_rate_scale: float = 1.0,
) -> np.ndarray:
    scaled = np.asarray(state, dtype=np.float64).copy()
    scaled[0:3] *= position_scale
    scaled[3:6] *= velocity_scale
    scaled[6:8] *= attitude_scale  # yaw remains unconstrained and unscaled
    scaled[9:12] *= angular_rate_scale
    return scaled


def generate_scaled_starts(
    episodes: int,
    seed: int,
    position_scale: float = 1.0,
    velocity_scale: float = 1.0,
    attitude_scale: float = 1.0,
    angular_rate_scale: float = 1.0,
) -> np.ndarray:
    nominal = generate_starting_conditions(episodes, seed=seed)
    return np.asarray([
        scale_initial_condition(state, position_scale, velocity_scale, attitude_scale, angular_rate_scale)
        for state in nominal
    ])


def _feature_indices(expanded_labels: list[str], selected: Iterable[str]) -> np.ndarray:
    selected = set(selected)
    unknown = selected.difference(expanded_labels)
    if unknown:
        raise ValueError(f"Observation corruption requested unknown features: {sorted(unknown)}")
    return np.asarray([index for index, label in enumerate(expanded_labels) if label in selected], dtype=np.int64)


def _perturb_state(state: np.ndarray, perturbation: HoverPerturbation) -> np.ndarray:
    result = state.copy()
    result[0:3] += np.asarray(perturbation.position_offset)
    result[3:6] += np.asarray(perturbation.velocity_impulse)
    result[6:9] += np.asarray(perturbation.attitude_offset)
    result[9:12] += np.asarray(perturbation.angular_rate_impulse)
    return result


def _pad_optional_vectors(records: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = sorted({key for record in records for key in record})
    result = {}
    for key in keys:
        width = max(np.asarray(record[key]).size for record in records if key in record)
        array = np.full((len(records), width), np.nan, dtype=np.float32)
        for index, record in enumerate(records):
            if key in record:
                values = np.asarray(record[key], dtype=np.float32).reshape(-1)
                array[index, :len(values)] = values
        result[key] = array
    return result


def _episode_dynamics(options: RolloutOptions, seed: int):
    """Return an optional randomized derivative and reproducibility metadata."""
    factor = float(options.dynamics_randomization_factor)
    info = get_dynamics_info()
    if factor == 0.0:
        return None, {}, float(info.omega_min), float(info.omega_max)
    if not 0.0 <= factor < 1.0:
        raise ValueError("dynamics_randomization_factor must be in [0, 1).")
    if info.name != "quadrotor_sim_matlab":
        raise ValueError("Dynamics randomization is currently supported only for the corrected Bebop 2 model.")
    try:
        from rl.utils.dynamics_models import quadrotor_sim_matlab_randomized as randomized
    except ImportError:
        from ..rl.utils.dynamics_models import quadrotor_sim_matlab_randomized as randomized

    parameters = randomized.sample_randomized_parameters(
        factor,
        rng=np.random.default_rng(seed),
        randomize_aerodynamic_coefficients=options.randomize_aerodynamic_coefficients,
    )
    rotor_yaw_sign = configured_dynamics_metadata().get("rotor_yaw_sign")
    rotor_yaw_sign = 1.0 if rotor_yaw_sign is None else float(rotor_yaw_sign)
    derivative = lambda state, action: randomized.dynamics(
        state, action, parameters=parameters, rotor_yaw_sign=rotor_yaw_sign
    )
    metadata = {
        "parameter_sample_seed": int(seed),
        "mass": float(parameters.mass),
        "Ixx": float(parameters.ixx),
        "Iyy": float(parameters.iyy),
        "Izz": float(parameters.izz),
        "tau": float(parameters.tau),
        "rho": float(parameters.rho),
        "rotor_radius": float(parameters.rotor_radius),
        "arm_x": float(parameters.arm_x),
        "arm_y": float(parameters.arm_y),
        "omega_min": float(parameters.omega_min),
        "omega_max": float(parameters.omega_max),
    }
    return derivative, metadata, float(parameters.omega_min), float(parameters.omega_max)


def _integrate_control_interval(
    state: np.ndarray,
    action: np.ndarray,
    control_dt: float,
    options: RolloutOptions,
    prev_derivative: np.ndarray | None,
    derivative_fn,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Hold one controller command over one or more physics substeps."""
    requested = options.integration_dt or control_dt
    if requested <= 0:
        raise ValueError("integration_dt must be positive when provided.")
    substeps = max(1, int(np.ceil(control_dt / requested)))
    substep_dt = control_dt / substeps
    next_state = state
    derivative = prev_derivative
    for _ in range(substeps):
        next_state, derivative = integrate_state(
            options.integration_method,
            next_state,
            action,
            substep_dt,
            prev_deriv=derivative,
            implicit_iters=options.implicit_iterations,
            derivative_fn=derivative_fn,
        )
    return next_state, derivative


def collect_rollout(
    model: torch.nn.Module,
    config: dict[str, Any],
    initial_state: np.ndarray,
    device: torch.device,
    criteria: HoverCriteria,
    near_criteria: HoverCriteria,
    options: RolloutOptions,
    normalization_dataset_path: str | None,
    seed: int,
) -> RolloutResult:
    """Collect one rollout using the project's dynamics/integrator/model path."""
    if options.dt <= 0 or options.duration <= 0:
        raise ValueError("Rollout dt and duration must be positive.")
    if options.actuator_delay_steps < 0:
        raise ValueError("actuator_delay_steps cannot be negative.")
    if options.memory_reset_interval < 0:
        raise ValueError("memory_reset_interval cannot be negative.")
    if options.model_timespan_mode not in {"matched", "nominal"}:
        raise ValueError("model_timespan_mode must be 'matched' or 'nominal'.")
    rng = np.random.default_rng(seed)
    input_labels = config["dataset"]["input_labels"]
    base_labels = input_labels_without_time(input_labels)
    expanded_labels = expand_feature_labels(base_labels)
    use_sequencing = bool(config.get("sequencing", {}).get("value", False))
    seq_len = int(config.get("sequencing", {}).get("seq_len", 1))
    sequence_length = max(1, seq_len)
    state = np.asarray(initial_state, dtype=np.float64).copy()
    derivative_fn, dynamics_parameters, omega_min, omega_max = _episode_dynamics(options, seed)
    raw_initial = build_input_vector(state, base_labels)
    hidden = None
    hidden_sizes: list[int] = []
    prev_derivative = None

    states_body = [state.copy()]
    state_times = [0.0]
    actions: list[np.ndarray] = []
    commanded_actions: list[np.ndarray] = []
    step_times: list[float] = []
    step_dt: list[float] = []
    observations: list[np.ndarray] = []
    normalized_observations: list[np.ndarray] = []
    model_inputs: list[np.ndarray] = []
    hidden_records: list[np.ndarray] = []
    internal_records: list[dict[str, np.ndarray]] = []
    internal_definitions: dict[str, str] = {}
    event_codes: list[int] = []
    phase_codes: list[int] = []
    region_history: list[bool] = []
    near_history: list[bool] = []
    settled_announced = False
    perturbed = False
    perturbation_index: int | None = None
    dropout_started_at: float | None = None
    dropout_ends_at: float | None = None
    dropout_frozen_values: np.ndarray | None = None
    dropout_restored = False
    numerical_failure = False
    noise_indices = _feature_indices(expanded_labels, options.observation_noise.features) if options.observation_noise.features else np.arange(len(expanded_labels))
    bias_indices = _feature_indices(expanded_labels, options.observation_bias.features) if options.observation_bias.features else np.arange(len(expanded_labels))
    blank_indices = (
        _feature_indices(expanded_labels, options.blank_observation_features)
        if options.blank_observation_features else np.empty(0, dtype=np.int64)
    )
    if options.observation_bias.value != 0.0 and bias_indices.size:
        raw_initial[bias_indices] += options.observation_bias.value
    if blank_indices.size:
        raw_initial[blank_indices] = 0.0
    norm_initial = normalize_input(raw_initial, base_labels, normalization_dataset_path)
    window = np.repeat(norm_initial[None, :], sequence_length, axis=0)
    dropout_indices = (
        _feature_indices(expanded_labels, options.observation_dropout.features)
        if options.observation_dropout and options.observation_dropout.features else np.empty(0, dtype=np.int64)
    )
    initial_action = np.clip((state[15:19] - omega_min) / (omega_max - omega_min), 0.0, 1.0)
    action_queue = [initial_action.copy() for _ in range(options.actuator_delay_steps)]

    while state_times[-1] < options.duration - 1e-12:
        now = state_times[-1]
        code = EVENT_BITS["episode_start"] if not actions else 0
        current_world = body_to_world_state(state)
        in_hover = bool(hover_mask(current_world[None, :], criteria)[0])
        in_near = bool(hover_mask(current_world[None, :], near_criteria)[0])
        if in_near and not any(near_history):
            code |= EVENT_BITS["near_target_entry"]
        if in_hover and not any(region_history):
            code |= EVENT_BITS["hover_region_entry"]
        near_history.append(in_near)
        region_history.append(in_hover)
        settle_idx = settling_index_at_times(np.asarray(region_history), np.asarray(state_times), criteria.dwell_time)
        just_settled = settle_idx is not None and not settled_announced
        if just_settled:
            code |= EVENT_BITS["settling"]
            settled_announced = True

        perturbation = options.perturbation
        perturb_now = False
        if perturbation is not None and not perturbed:
            perturb_now = bool(perturbation.after_settled_hover and just_settled)
            if not perturbation.after_settled_hover and perturbation.onset_time is not None:
                perturb_now = now >= perturbation.onset_time
        if perturb_now:
            state = _perturb_state(state, perturbation)
            states_body[-1] = state.copy()
            current_world = body_to_world_state(state)
            region_history[-1] = bool(hover_mask(current_world[None, :], criteria)[0])
            near_history[-1] = bool(hover_mask(current_world[None, :], near_criteria)[0])
            code |= EVENT_BITS["perturbation_onset"]
            perturbation_index = len(actions)
            perturbed = True

        dropout = options.observation_dropout
        if dropout is not None and dropout_started_at is None and dropout.duration > 0 and dropout_indices.size:
            trigger = (
                (dropout.trigger == "time" and dropout.onset_time is not None and now >= dropout.onset_time)
                or (dropout.trigger == "near_target" and in_near)
                or (dropout.trigger == "settled_hover" and just_settled)
            )
            if trigger:
                dropout_started_at = now
                dropout_ends_at = now + dropout.duration
                code |= EVENT_BITS["dropout_onset"]
        if dropout_started_at is not None and not dropout_restored and now >= float(dropout_ends_at):
            dropout_restored = True
            code |= EVENT_BITS["dropout_restoration"]

        raw_observation = build_input_vector(state, base_labels)
        if options.observation_bias.value != 0.0 and bias_indices.size:
            raw_observation[bias_indices] += options.observation_bias.value
        if options.observation_noise.std > 0 and noise_indices.size:
            raw_observation[noise_indices] += rng.normal(0.0, options.observation_noise.std, size=len(noise_indices))
        if blank_indices.size:
            raw_observation[blank_indices] = 0.0
        dropout_active = dropout_started_at is not None and now < float(dropout_ends_at)
        if dropout_active:
            if dropout.mode == "zero":
                raw_observation[dropout_indices] = 0.0
            elif dropout.mode == "freeze":
                if dropout_frozen_values is None:
                    dropout_frozen_values = raw_observation[dropout_indices].copy()
                raw_observation[dropout_indices] = dropout_frozen_values
            else:
                raise ValueError("Observation dropout mode must be 'zero' or 'freeze'.")
        normalized = normalize_input(raw_observation, base_labels, normalization_dataset_path)
        window[-1] = normalized
        input_tensor = make_model_observation(window, use_sequencing=use_sequencing, device=device)

        actual_dt = options.dt
        if options.timing_jitter_std > 0:
            actual_dt = max(options.dt * 0.05, options.dt + rng.normal(0.0, options.timing_jitter_std))
        actual_dt = min(actual_dt, options.duration - now)
        model_dt = actual_dt if options.model_timespan_mode == "matched" else (options.nominal_model_dt or options.dt)
        timespan = None
        if getattr(model, "with_time", False):
            timespan = torch.tensor(model_dt, dtype=torch.float32, device=device).reshape(1, 1, 1)

        if options.memory_reset_interval and actions and len(actions) % options.memory_reset_interval == 0:
            hidden = None
            code |= EVENT_BITS["memory_reset"]

        if options.record_internal:
            quantities, definitions = extract_temporal_quantities(model, input_tensor, hidden, timespan)
            internal_records.append(quantities)
            internal_definitions.update(definitions)
        else:
            internal_records.append({})
        with torch.inference_mode():
            prediction, next_hidden = model_output_and_hidden(model(input_tensor, hx=hidden, timespans=timespan))
        commanded_action = torch.clamp(prediction, min=0.0, max=1.0).reshape(-1, prediction.shape[-1])[-1].cpu().numpy()
        if action_queue:
            action = action_queue.pop(0)
            action_queue.append(commanded_action.copy())
        else:
            action = commanded_action
        if options.record_hidden:
            flat_hidden, sizes = flatten_hidden(next_hidden)
            if not hidden_sizes and sizes:
                hidden_sizes = sizes
            hidden_records.append(flat_hidden)

        observations.append(raw_observation.copy())
        normalized_observations.append(normalized.copy())
        model_inputs.append(window.copy())
        actions.append(action)
        commanded_actions.append(commanded_action)
        step_times.append(now)
        step_dt.append(actual_dt)
        event_codes.append(code)
        phase_codes.append(2 if settled_announced and not perturb_now else (1 if in_near else 0))

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            next_state, prev_derivative = _integrate_control_interval(
                state, action, actual_dt, options, prev_derivative, derivative_fn,
            )
        hidden = next_hidden
        if not np.all(np.isfinite(next_state)):
            numerical_failure = True
            event_codes[-1] |= EVENT_BITS["failure_onset"]
            states_body.append(next_state.copy())
            state_times.append(now + actual_dt)
            break
        state = next_state
        states_body.append(state.copy())
        state_times.append(now + actual_dt)
        next_raw = build_input_vector(state, base_labels)
        if blank_indices.size:
            next_raw[blank_indices] = 0.0
        next_normalized = normalize_input(next_raw, base_labels, normalization_dataset_path)
        if sequence_length > 1:
            window = np.concatenate([window[1:], next_normalized[None, :]], axis=0)
        else:
            window = next_normalized[None, :]

    states_body_array = np.asarray(states_body, dtype=np.float64)
    states_world = np.asarray([body_to_world_state(item) for item in states_body_array], dtype=np.float64)
    hidden_array = None
    if options.record_hidden:
        width = max((len(item) for item in hidden_records), default=0)
        hidden_array = np.full((len(hidden_records), width), np.nan, dtype=np.float32)
        for index, item in enumerate(hidden_records):
            hidden_array[index, :len(item)] = item
    return RolloutResult(
        states_body=states_body_array,
        states_world=states_world,
        actions=np.asarray(actions, dtype=np.float32),
        commanded_actions=np.asarray(commanded_actions, dtype=np.float32),
        state_times=np.asarray(state_times, dtype=np.float64),
        step_times=np.asarray(step_times, dtype=np.float64),
        step_dt=np.asarray(step_dt, dtype=np.float64),
        observations=np.asarray(observations, dtype=np.float32),
        normalized_observations=np.asarray(normalized_observations, dtype=np.float32),
        model_inputs=np.asarray(model_inputs, dtype=np.float32),
        event_codes=np.asarray(event_codes, dtype=np.int64),
        phase_codes=np.asarray(phase_codes, dtype=np.int8),
        hidden=hidden_array,
        hidden_component_sizes=hidden_sizes,
        internals=_pad_optional_vectors(internal_records),
        internal_definitions=internal_definitions,
        perturbation_index=perturbation_index,
        dropout_interval=None if dropout_started_at is None else (dropout_started_at, float(dropout_ends_at)),
        dynamics_parameters=dynamics_parameters,
        numerical_failure=numerical_failure,
    )


def perturbation_metrics(result: RolloutResult, criteria: HoverCriteria) -> dict[str, Any]:
    if result.perturbation_index is None:
        return {}
    index = result.perturbation_index
    state_index = min(index, len(result.states_world) - 1)
    states = result.states_world[state_index:]
    times = result.state_times[state_index:] - result.state_times[state_index]
    region = hover_mask(states, criteria)
    recovered = settling_index_at_times(region, times, criteria.dwell_time)
    if recovered is not None and index + recovered < len(result.event_codes):
        result.event_codes[index + recovered] |= EVENT_BITS["perturbation_recovery"]
    pos = position_error(states, criteria.target_position)
    vel = np.linalg.norm(states[:, 3:6], axis=1)
    attitude = np.linalg.norm(states[:, 6:8], axis=1)
    rates = np.linalg.norm(states[:, 9:12], axis=1)
    actions = result.actions[index:]
    from .metrics import rms_action, rms_action_delta
    return {
        "perturbation_applied": True,
        "perturbation_time": float(result.step_times[index]),
        "perturbation_recovered": recovered is not None,
        "perturbation_recovery_time": None if recovered is None else float(times[recovered]),
        "perturbation_peak_position_deviation": float(np.max(pos)),
        "perturbation_peak_velocity": float(np.max(vel)),
        "perturbation_peak_attitude": float(np.max(attitude)),
        "perturbation_peak_angular_rate": float(np.max(rates)),
        "perturbation_final_position_error": float(pos[-1]),
        "perturbation_recovery_control_effort": rms_action(actions),
        "perturbation_recovery_action_smoothness": rms_action_delta(actions),
    }


def dropout_metrics(result: RolloutResult, criteria: HoverCriteria) -> dict[str, Any]:
    if result.dropout_interval is None:
        return {}
    onset, restoration = result.dropout_interval
    onset_index = min(int(np.searchsorted(result.state_times, onset)), len(result.states_world) - 1)
    restoration_index = min(int(np.searchsorted(result.state_times, restoration)), len(result.states_world) - 1)
    states_after_onset = result.states_world[onset_index:]
    states_after_restoration = result.states_world[restoration_index:]
    relative_times = result.state_times[restoration_index:] - result.state_times[restoration_index]
    region = hover_mask(states_after_restoration, criteria)
    recovered = settling_index_at_times(region, relative_times, criteria.dwell_time)
    if recovered is not None and restoration_index + recovered < len(result.event_codes):
        result.event_codes[restoration_index + recovered] |= EVENT_BITS["dropout_recovery"]
    pos = position_error(states_after_onset, criteria.target_position)
    velocity = np.linalg.norm(states_after_onset[:, 3:6], axis=1)
    return {
        "dropout_applied": True,
        "dropout_onset_time": float(onset),
        "dropout_restoration_time": float(restoration),
        "dropout_recovered": recovered is not None,
        "dropout_recovery_time": None if recovered is None else float(relative_times[recovered]),
        "dropout_peak_position_deviation": float(np.max(pos)),
        "dropout_peak_velocity": float(np.max(velocity)),
        "dropout_final_position_error": float(pos[-1]),
        "dropout_final_velocity": float(velocity[-1]),
    }


def _concatenate_steps(results: list[RolloutResult], rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    episode_ids = np.concatenate([np.full(len(result.actions), index, dtype=np.int64) for index, result in enumerate(results)])
    step_indices = np.concatenate([np.arange(len(result.actions), dtype=np.int64) for result in results])
    payload: dict[str, np.ndarray] = {
        "episode_id": episode_ids,
        "step": step_indices,
        "time": np.concatenate([result.step_times for result in results]),
        "dt": np.concatenate([result.step_dt for result in results]),
        "state_body": np.concatenate([result.states_body[:-1] for result in results]),
        "state_world": np.concatenate([result.states_world[:-1] for result in results]),
        "observation": np.concatenate([result.observations for result in results]),
        "normalized_observation": np.concatenate([result.normalized_observations for result in results]),
        "model_input": np.concatenate([result.model_inputs for result in results]),
        "action": np.concatenate([result.actions for result in results]),
        "commanded_action": np.concatenate([result.commanded_actions for result in results]),
        "event_code": np.concatenate([result.event_codes for result in results]),
        "phase_code": np.concatenate([result.phase_codes for result in results]),
        "position_error": np.concatenate([position_error(result.states_world[:-1]) for result in results]),
        "velocity_magnitude": np.concatenate([np.linalg.norm(result.states_world[:-1, 3:6], axis=1) for result in results]),
        "attitude_roll_pitch_magnitude": np.concatenate([np.linalg.norm(result.states_world[:-1, 6:8], axis=1) for result in results]),
        "angular_rate_magnitude": np.concatenate([np.linalg.norm(result.states_world[:-1, 9:12], axis=1) for result in results]),
        "terminal_state_world": np.stack([result.states_world[-1] for result in results]),
        "terminal_state_body": np.stack([result.states_body[-1] for result in results]),
        "initial_state_body": np.stack([result.states_body[0] for result in results]),
        "terminated": np.concatenate([
            np.asarray([False] * max(0, len(result.actions) - 1) + [result.numerical_failure], dtype=bool)
            for result in results
        ]),
        "truncated": np.concatenate([
            np.asarray([False] * max(0, len(result.actions) - 1) + [bool(row["truncated"])], dtype=bool)
            for result, row in zip(results, rows)
        ]),
        "failure_reason": np.concatenate([
            np.asarray([""] * max(0, len(result.actions) - 1) + [str(row["failure_reason"])], dtype="U64")
            for result, row in zip(results, rows)
        ]),
    }
    if results and all(result.hidden is not None for result in results):
        payload["hidden"] = np.concatenate([result.hidden for result in results])
    internal_keys = sorted({key for result in results for key in result.internals})
    for key in internal_keys:
        widths = [result.internals[key].shape[1] for result in results if key in result.internals]
        width = max(widths)
        chunks = []
        for result in results:
            chunk = np.full((len(result.actions), width), np.nan, dtype=np.float32)
            if key in result.internals:
                values = result.internals[key]
                chunk[:, :values.shape[1]] = values
            chunks.append(chunk)
        payload[f"internal_{key}"] = np.concatenate(chunks)
    return payload


def evaluate_closed_loop(
    model: torch.nn.Module,
    config: dict[str, Any],
    checkpoint_path: Path,
    config_path: Path,
    project_root: Path,
    output_dir: Path,
    device: torch.device,
    episodes: int,
    seed: int,
    criteria: HoverCriteria,
    options: RolloutOptions,
    starts: np.ndarray | None = None,
    position_scale: float = 1.0,
    velocity_scale: float = 1.0,
    attitude_scale: float = 1.0,
    angular_rate_scale: float = 1.0,
    near_target_scale: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any], list[RolloutResult]]:
    if near_target_scale < 1.0:
        raise ValueError("near_target_scale must be at least 1.0.")
    dynamics_metadata = configure_dynamics_from_config(config, project_root)
    near_criteria = HoverCriteria(
        position_tolerance=near_target_scale * criteria.position_tolerance,
        velocity_tolerance=near_target_scale * criteria.velocity_tolerance,
        attitude_tolerance=None if criteria.attitude_tolerance is None else near_target_scale * criteria.attitude_tolerance,
        angular_rate_tolerance=None if criteria.angular_rate_tolerance is None else near_target_scale * criteria.angular_rate_tolerance,
        dwell_time=0.0,
        target_position=criteria.target_position,
    )
    if starts is None:
        starts = generate_scaled_starts(
            episodes, seed, position_scale, velocity_scale, attitude_scale, angular_rate_scale
        )
    starts = np.asarray(starts, dtype=np.float64)
    if len(starts) != episodes:
        raise ValueError("Number of supplied initial states does not equal episodes.")
    norm_path = config["dataset"].get("normalization_dataset_path", config["dataset"].get("train_path"))
    if norm_path is not None:
        norm_candidate = Path(norm_path)
        norm_path = str(norm_candidate.resolve() if norm_candidate.is_absolute() else (project_root / norm_candidate).resolve())

    results: list[RolloutResult] = []
    rows: list[dict[str, Any]] = []
    for episode_id, start in enumerate(starts):
        result = collect_rollout(
            model, config, start, device, criteria, near_criteria, options,
            normalization_dataset_path=norm_path, seed=seed + episode_id,
        )
        row = episode_metrics(
            result.states_world, result.actions, options.dt, criteria, near_criteria,
            state_times=result.state_times,
        )
        if result.numerical_failure:
            row.update({"success": False, "failure_reason": "numerical_failure", "terminated": True, "truncated": False})
        recovery_metrics = perturbation_metrics(result, criteria)
        dropout_recovery_metrics = dropout_metrics(result, criteria)
        row.update(recovery_metrics)
        row.update(dropout_recovery_metrics)
        if recovery_metrics.get("perturbation_applied"):
            row["success"] = bool(recovery_metrics["perturbation_recovered"])
            row["failure_reason"] = "success" if row["success"] else "perturbation_not_recovered"
            row["truncated"] = not row["success"]
        if dropout_recovery_metrics.get("dropout_applied"):
            row["success"] = bool(dropout_recovery_metrics["dropout_recovered"])
            row["failure_reason"] = "success" if row["success"] else "dropout_not_recovered"
            row["truncated"] = not row["success"]
        row.update({
            "episode_id": episode_id,
            "initial_dx": float(start[0]), "initial_dy": float(start[1]), "initial_dz": float(start[2]),
            "initial_velocity_magnitude": float(np.linalg.norm(start[3:6])),
            "initial_roll_pitch_magnitude": float(np.linalg.norm(start[6:8])),
            "initial_angular_rate_magnitude": float(np.linalg.norm(start[9:12])),
        })
        row.update({f"dynamics_{key}": value for key, value in result.dynamics_parameters.items()})
        rows.append(row)
        results.append(result)

    summary = aggregate_episode_metrics(rows)
    ci_low, ci_high = wilson_interval(summary["success_count"], summary["episodes"])
    summary.update({"hover_success_wilson95_low": ci_low, "hover_success_wilson95_high": ci_high})
    input_distribution = {
        "source": "utils.quadrotor_sim.generate_starting_conditions",
        "position": "dx,dy = signed uniform magnitude [1,5]; dz uniform [-1,1]",
        "velocity": "each axis uniform [-0.5,0.5]",
        "roll_pitch": "each uniform [-2*pi/9,2*pi/9]",
        "yaw": "uniform [-pi,pi], unconstrained by hover success and not scaled",
        "angular_rates": "each uniform [-1,1]",
        "external_moments": "each uniform [-0.01,0.01]",
    }
    internal_definitions = {}
    for result in results:
        internal_definitions.update(result.internal_definitions)
    metadata = {
        **software_metadata(project_root),
        "analysis": "closed_loop_fixed_hover",
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "architecture": architecture_name(config),
        "training_seed": config.get("training", {}).get("seed"),
        "evaluation_seed": seed,
        "dataset_split": "randomized_initial_conditions",
        "evaluation_episodes": episodes,
        "device": str(device),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "target_hover_position": criteria.target_position,
        "hover_success_criteria": criteria.to_dict(),
        "near_target_criteria": near_criteria.to_dict(),
        "near_target_scale": near_target_scale,
        "yaw_penalized": False,
        "simulator": {
            "dynamics": "utils.quadrotor_sim.dynamics",
            **dynamics_metadata,
            "integration_method": options.integration_method,
            "integration_dt": options.integration_dt,
            "implicit_iterations": options.implicit_iterations,
            "nominal_dt": options.dt,
            "control_dt": options.dt,
            "duration": options.duration,
            "model_timespan_mode": options.model_timespan_mode,
            "nominal_model_dt": options.nominal_model_dt,
            "timing_jitter_std": options.timing_jitter_std,
            "actuator_delay_steps": options.actuator_delay_steps,
            "actuator_delay_seconds_nominal": options.actuator_delay_steps * options.dt,
            "dynamics_randomization_factor": options.dynamics_randomization_factor,
            "randomize_aerodynamic_coefficients": options.randomize_aerodynamic_coefficients,
        },
        "initial_conditions": {
            **input_distribution,
            "position_scale": position_scale,
            "velocity_scale": velocity_scale,
            "attitude_scale": attitude_scale,
            "angular_rate_scale": angular_rate_scale,
        },
        "robustness": {
            "memory_reset_interval": options.memory_reset_interval,
            "memory_reset_scope": "recurrent state only; explicit model input windows are retained",
            "observation_bias": asdict(options.observation_bias),
            "observation_noise": asdict(options.observation_noise),
            "observation_dropout": None if options.observation_dropout is None else asdict(options.observation_dropout),
            "blank_observation_features": list(options.blank_observation_features),
            "perturbation": None if options.perturbation is None else asdict(options.perturbation),
            "liquid_freeze": options.liquid_freeze,
        },
        "action_coordinates": "applied dimensionless motor command fraction clipped to [0,1] before actuator dynamics; commanded_action is stored separately",
        "mec_definition": "sum of all applied motor command fractions multiplied by per-step dt; retained alongside RMS effort",
        "record_hidden": options.record_hidden,
        "hidden_component_sizes": results[0].hidden_component_sizes if results else [],
        "record_internal": options.record_internal,
        "internal_quantity_definitions": internal_definitions,
        "ncp_wiring": ncp_wiring_metadata(model),
        "event_bits": EVENT_BITS,
        "state_labels": STATE_LABELS,
        "observation_labels": expand_feature_labels(input_labels_without_time(config["dataset"]["input_labels"])),
        "phase_codes": {"0": "recovery", "1": "approach_or_near_target", "2": "settled_hover"},
        "sample_efficiency": config.get("sample_efficiency", {}),
        "training": config.get("training_metadata", {}),
        "dataset_metadata": config.get("dataset_metadata", {}),
    }
    write_result_bundle(output_dir, metadata, rows, summary, steps=_concatenate_steps(results, rows))
    return summary, metadata, results
