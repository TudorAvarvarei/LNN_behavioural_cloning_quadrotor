"""Confidence intervals and seed-level aggregation."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Iterable, Mapping

import numpy as np


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if trials <= 0:
        return float("nan"), float("nan")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie between zero and trials.")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _t_critical_975(df: int) -> float:
    """Two-sided 95% t critical value, with an optional SciPy fast path."""
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:
        # Exact-enough table for the small seed counts typical in this project.
        table = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
            16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
            25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
        }
        eligible = [key for key in table if key >= df]
        return table[min(eligible)] if eligible else 1.960


def student_t_interval(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float]:
    values = np.asarray(list(values), dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    mean = float(values.mean())
    if values.size == 1:
        return mean, mean
    if not np.isclose(confidence, 0.95):
        try:
            from scipy.stats import t
            critical = float(t.ppf(0.5 + confidence / 2.0, values.size - 1))
        except ImportError as exc:
            raise RuntimeError("Non-95% Student-t intervals require scipy.") from exc
    else:
        critical = _t_critical_975(values.size - 1)
    half = critical * float(values.std(ddof=1)) / math.sqrt(values.size)
    return mean - half, mean + half


def aggregate_training_seeds(
    rows: Iterable[Mapping[str, Any]],
    metric: str,
    architecture_key: str = "architecture",
    seed_key: str = "training_seed",
) -> list[dict[str, Any]]:
    """Aggregate seed-level means without treating episodes as training runs."""
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        value = row.get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        key = (str(row.get(architecture_key, "unknown")), str(row.get(seed_key, "unknown")))
        grouped.setdefault(key, []).append(float(value))

    by_architecture: dict[str, list[tuple[str, float]]] = {}
    for (architecture, seed), values in grouped.items():
        by_architecture.setdefault(architecture, []).append((seed, float(np.mean(values))))

    result = []
    for architecture, seed_values in sorted(by_architecture.items()):
        means = np.asarray([value for _, value in seed_values], dtype=np.float64)
        ci_low, ci_high = student_t_interval(means)
        result.append({
            "architecture": architecture,
            "metric": metric,
            "training_seeds": len(seed_values),
            "seed_means": {seed: value for seed, value in seed_values},
            "mean_across_seed_means": float(means.mean()),
            "std_across_seed_means": float(means.std(ddof=1)) if len(means) >= 2 else 0.0,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
        })
    return result
