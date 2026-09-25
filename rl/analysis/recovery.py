"""Practical, explicitly defined perturbation/dropout recovery metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import read_json, write_json
from .rollout import load_steps


def recovery_metrics(
    result_dir: str | Path,
    *,
    event: str = "perturbation_onset",
    position_band_m: float = 0.20,
    rate_band_rad_s: float = 0.20,
    dwell_s: float = 0.25,
) -> dict[str, object]:
    """Measure return to the pre-event position/rate neighborhood.

    Settling means remaining simultaneously within both bands for ``dwell_s``.
    This is a trajectory-recovery diagnostic, not a Lyapunov certificate.
    """

    path = Path(result_dir)
    steps = load_steps(path)
    dt = float(read_json(path / "metadata.json")["dt"])
    flags = np.asarray(steps[event], dtype=bool)
    dwell_steps = max(1, int(round(dwell_s / dt)))
    rows = []
    for index in np.flatnonzero(flags):
        episode = steps["episode_id"][index]
        episode_end = index
        while episode_end + 1 < len(flags) and steps["episode_id"][episode_end + 1] == episode:
            episode_end += 1
        reference_index = max(index - 1, 0)
        state = steps["true_state"][index:episode_end + 1]
        reference = steps["true_state"][reference_index]
        position_error = np.linalg.norm(state[:, 0:3] - reference[0:3], axis=1)
        rate_error = np.linalg.norm(state[:, 9:12] - reference[9:12], axis=1)
        inside = (position_error <= position_band_m) & (rate_error <= rate_band_rad_s)
        settled_at = None
        for offset in range(max(0, len(inside) - dwell_steps + 1)):
            if np.all(inside[offset:offset + dwell_steps]):
                settled_at = offset
                break
        action = steps["motor_command_01"][index:episode_end + 1]
        delta = np.diff(action, axis=0)
        rows.append({
            "episode_id": int(episode),
            "peak_position_deviation_m": float(np.max(position_error)),
            "peak_rate_deviation_rad_s": float(np.max(rate_error)),
            "position_overshoot_m": float(max(0.0, np.max(position_error) - position_error[0])),
            "recovery_time_s": float(settled_at * dt) if settled_at is not None else None,
            "settled": settled_at is not None,
            "control_effort_rms": float(np.sqrt(np.mean(np.sum(action * action, axis=1)))),
            "control_delta_rms": float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))) if len(delta) else None,
            "position_error_turning_points": int(np.count_nonzero(np.diff(np.sign(np.diff(position_error))))),
        })
    result = {
        "definition": {
            "reference": "true physical state immediately before event",
            "position_band_m": position_band_m,
            "angular_rate_band_rad_s": rate_band_rad_s,
            "minimum_dwell_s": dwell_s,
        },
        "events": rows,
    }
    write_json(path / f"recovery_{event}.json", result)
    return result


def task_recovery_metrics(
    result_dir: str | Path,
    *,
    event: str = "perturbation_onset",
    horizon_s: float = 2.0,
) -> dict[str, object]:
    """Measure post-event gate progression without a fixed-position reference.

    This is an operational recovery proxy for a moving course, not a settling
    time. Compare it against the zero-stress condition on the same seeds.
    """

    path = Path(result_dir)
    steps = load_steps(path)
    dt = float(read_json(path / "metadata.json")["dt"])
    flags = np.asarray(steps[event], dtype=bool)
    episode_ids = np.asarray(steps["episode_id"])
    gate_crossings = np.asarray(steps["gate_crossing"], dtype=bool)
    terminated = np.asarray(steps["terminated"], dtype=bool)
    truncated = np.asarray(steps["truncated"], dtype=bool)
    rows = []
    for index in np.flatnonzero(flags):
        episode = episode_ids[index]
        end = index
        while end + 1 < len(flags) and episode_ids[end + 1] == episode:
            end += 1
        horizon_end = min(end, index + max(1, int(round(horizon_s / dt))))
        next_gate = np.flatnonzero(gate_crossings[index:end + 1])
        next_gate_offset = int(next_gate[0]) if len(next_gate) else None
        fully_observed = horizon_end < end or (horizon_end == end and (end - index) * dt >= horizon_s)
        rows.append({
            "episode_id": int(episode),
            "time_to_next_gate_s": next_gate_offset * dt if next_gate_offset is not None else None,
            "crossed_next_gate": next_gate_offset is not None,
            "gates_within_horizon": int(np.count_nonzero(gate_crossings[index:horizon_end + 1])),
            "gate_within_horizon": bool(np.any(gate_crossings[index:horizon_end + 1])),
            "horizon_fully_observed": bool(fully_observed),
            "terminated_before_horizon": bool(terminated[end] and not fully_observed),
            "truncated_before_horizon": bool(truncated[end] and not fully_observed),
            "reward_within_horizon": float(np.sum(steps["reward"][index:horizon_end + 1])),
        })
    result = {
        "definition": {
            "event": event,
            "horizon_s": horizon_s,
            "reference": "valid gate crossings and survival after the event, not pre-event absolute position",
            "interpretation": "operational moving-course recovery proxy; compare to zero-stress same-seed rollouts",
            "censoring": "time_to_next_gate_s is null when no next gate is crossed before episode end",
        },
        "events": rows,
    }
    write_json(path / f"task_recovery_{event}.json", result)
    return result
