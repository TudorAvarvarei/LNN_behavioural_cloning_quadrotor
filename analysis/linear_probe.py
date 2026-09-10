"""Trajectory-disjoint ridge probes from recurrent state to true simulator state."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


PROBE_TARGETS = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
PROBE_GROUPS = {
    "position": (0, 1, 2),
    "velocity": (3, 4, 5),
    "attitude": (6, 7, 8),
    "angular_rates": (9, 10, 11),
}


def split_probe_episodes(
    episode_ids: Iterable[int],
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(np.asarray(list(episode_ids), dtype=np.int64))
    if unique.size < 2:
        raise ValueError("At least two complete episodes are required for a probe split.")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0,1).")
    shuffled = np.random.default_rng(seed).permutation(unique)
    test_count = min(unique.size - 1, max(1, int(round(unique.size * test_fraction))))
    return np.sort(shuffled[test_count:]), np.sort(shuffled[:test_count])


def r2_score(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shapes differ.")
    residual = np.sum(np.square(target - prediction), axis=0)
    total = np.sum(np.square(target - np.mean(target, axis=0, keepdims=True)), axis=0)
    return np.where(total > 1e-15, 1.0 - residual / total, np.where(residual <= 1e-15, 1.0, 0.0))


def ridge_probe(
    train_hidden: np.ndarray,
    train_target: np.ndarray,
    test_hidden: np.ndarray,
    test_target: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fit all feature/target scaling exclusively on probe-training rows."""
    train_hidden = np.asarray(train_hidden, dtype=np.float64)
    test_hidden = np.asarray(test_hidden, dtype=np.float64)
    train_target = np.asarray(train_target, dtype=np.float64)
    test_target = np.asarray(test_target, dtype=np.float64)
    x_mean = train_hidden.mean(axis=0)
    x_scale = train_hidden.std(axis=0)
    x_scale[x_scale < 1e-12] = 1.0
    y_mean = train_target.mean(axis=0)
    y_scale = train_target.std(axis=0)
    y_scale[y_scale < 1e-12] = 1.0
    x_train = (train_hidden - x_mean) / x_scale
    y_train = (train_target - y_mean) / y_scale
    x_test = (test_hidden - x_mean) / x_scale
    design = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    regularizer = np.eye(design.shape[1]) * alpha
    regularizer[-1, -1] = 0.0
    weights = np.linalg.solve(design.T @ design + regularizer, design.T @ y_train)
    prediction = (np.concatenate([x_test, np.ones((len(x_test), 1))], axis=1) @ weights) * y_scale + y_mean
    return prediction, {
        "x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean, "y_scale": y_scale,
        "weights": weights,
    }


def evaluate_linear_probe(
    hidden: np.ndarray,
    true_states: np.ndarray,
    episode_ids: np.ndarray,
    phase_codes: np.ndarray | None = None,
    test_fraction: float = 0.25,
    seed: int = 42,
    alpha: float = 1.0,
) -> dict[str, Any]:
    hidden = np.asarray(hidden, dtype=np.float64)
    true_states = np.asarray(true_states, dtype=np.float64)
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    if hidden.ndim != 2 or true_states.ndim != 2 or true_states.shape[1] < 12:
        raise ValueError("Expected hidden=(N,H) and true_states=(N,>=12).")
    if not (len(hidden) == len(true_states) == len(episode_ids)):
        raise ValueError("Probe arrays have inconsistent lengths.")
    finite = np.all(np.isfinite(hidden), axis=1) & np.all(np.isfinite(true_states[:, :12]), axis=1)
    hidden, true_states, episode_ids = hidden[finite], true_states[finite], episode_ids[finite]
    if phase_codes is not None:
        phase_codes = np.asarray(phase_codes)[finite]
    train_episodes, test_episodes = split_probe_episodes(episode_ids, test_fraction=test_fraction, seed=seed)
    train_mask = np.isin(episode_ids, train_episodes)
    test_mask = np.isin(episode_ids, test_episodes)

    def evaluate_masks(train_rows: np.ndarray, test_rows: np.ndarray) -> dict[str, Any] | None:
        if train_rows.sum() < 2 or test_rows.sum() < 2:
            return None
        prediction, _ = ridge_probe(
            hidden[train_rows], true_states[train_rows, :12],
            hidden[test_rows], true_states[test_rows, :12], alpha=alpha,
        )
        scores = r2_score(true_states[test_rows, :12], prediction)
        result: dict[str, Any] = {
            "train_samples": int(train_rows.sum()),
            "test_samples": int(test_rows.sum()),
            "r2_per_variable": {name: float(score) for name, score in zip(PROBE_TARGETS, scores)},
        }
        result["grouped_mean_r2"] = {
            name: float(np.mean(scores[list(indices)])) for name, indices in PROBE_GROUPS.items()
        }
        return result

    result: dict[str, Any] = {
        "split_unit": "complete_trajectory",
        "train_episode_ids": train_episodes,
        "test_episode_ids": test_episodes,
        "alpha": float(alpha),
        "overall": evaluate_masks(train_mask, test_mask),
    }
    if phase_codes is not None:
        names = {0: "recovery", 1: "approach", 2: "stabilized_hover"}
        result["by_phase"] = {
            name: evaluate_masks(train_mask & (phase_codes == code), test_mask & (phase_codes == code))
            for code, name in names.items()
        }
    return result
