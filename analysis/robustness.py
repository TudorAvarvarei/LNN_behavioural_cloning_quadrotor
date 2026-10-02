"""Robustness-curve comparisons against an explicit nominal baseline."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from .metrics import degradation


DEFAULT_INITIAL_CONDITION_SCALES = (1.0, 1.5, 2.0, 3.0)


def add_baseline_degradation(
    rows: list[dict[str, Any]],
    baseline_index: int = 0,
    metrics: Mapping[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """Add absolute/percentage degradation (bool says higher-is-better)."""
    if not rows:
        return rows
    metrics = metrics or {
        "hover_success_rate": True,
        "settling_time_mean": False,
        "final_position_error_mean": False,
        "steady_state_position_error_mean": False,
        "rms_velocity_mean": False,
        "control_effort_rms_mean": False,
        "action_delta_rms_mean": False,
    }
    baseline = rows[baseline_index]
    for row in rows:
        for metric, higher_is_better in metrics.items():
            if metric not in row or metric not in baseline:
                continue
            value, reference = row[metric], baseline[metric]
            if value is None or reference is None:
                continue
            values = degradation(float(value), float(reference), higher_is_better=higher_is_better)
            row[f"{metric}_absolute_degradation"] = values["absolute_degradation"]
            row[f"{metric}_percentage_degradation"] = values["percentage_degradation"]
    return rows


def normalized_robustness_auc(levels: Iterable[float], values: Iterable[float]) -> float:
    levels = np.asarray(list(levels), dtype=np.float64)
    values = np.asarray(list(values), dtype=np.float64)
    finite = np.isfinite(levels) & np.isfinite(values)
    levels, values = levels[finite], values[finite]
    if len(levels) < 2 or np.ptp(levels) <= 0:
        return float("nan")
    order = np.argsort(levels)
    levels, values = levels[order], values[order]
    return float(np.trapz(values, levels) / np.ptp(levels))


def first_degradation_level(
    levels: Iterable[float],
    percentages: Iterable[float],
    threshold_percent: float,
) -> float | None:
    pairs = sorted(zip(levels, percentages), key=lambda item: item[0])
    for level, percentage in pairs:
        if np.isfinite(float(percentage)) and float(percentage) >= threshold_percent:
            return float(level)
    return None


def robustness_summary(
    rows: list[dict[str, Any]],
    level_key: str,
    threshold_percent: float = 20.0,
    baseline_index: int = 0,
) -> dict[str, Any]:
    rows = add_baseline_degradation(rows, baseline_index=baseline_index)
    levels = [float(row[level_key]) for row in rows]
    success = [float(row.get("hover_success_rate", np.nan)) for row in rows]
    degradation_values = [float(row.get("hover_success_rate_percentage_degradation", np.nan)) for row in rows]
    return {
        "level_key": level_key,
        "baseline_level": float(rows[baseline_index][level_key]),
        "conditions": rows,
        "normalized_success_auc": normalized_robustness_auc(levels, success),
        "degradation_threshold_percent": threshold_percent,
        "first_success_degradation_level": first_degradation_level(levels, degradation_values, threshold_percent),
    }
