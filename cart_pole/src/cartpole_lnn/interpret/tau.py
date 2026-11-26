"""Time-constant analysis for liquid cores and the fixed-tau CT-RNN control.

Records per-neuron effective time constants during perturbed evaluation
episodes and builds perturbation-triggered averages: tau aligned to impulse
onset, averaged over events. The BC-vs-RL contrast on identical architectures
is the headline comparison. CT-RNN traces are expected to be constant; this
negative control separates continuous-time dynamics from liquid adaptation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..envs import make_env
from ..eval.rollout import PolicyController, rollout


def record_tau_traces(policy, device, obs_type: str, n_episodes: int = 10, seed: int = 7000, perturb: dict | None = None, env_kwargs: dict | None = None):
    perturb = perturb or {"magnitude": 7.5, "duration": 3, "n_impulses": 2}
    env = make_env(obs_type, perturb=perturb, **(env_kwargs or {}))
    ctrl = PolicyController(policy, device, deterministic=True, record=True)
    return rollout(ctrl, env, n_episodes=n_episodes, seed=seed, record=True)


def perturbation_triggered_average(traces: list[dict], pre: int = 25, post: int = 75) -> dict:
    """Stack tau windows around each impulse onset. Returns
    {"window": (n_events, pre+post, n_neurons), "t": offsets}."""
    windows = []
    for tr in traces:
        tau, pf = tr["tau"], tr["perturb_force"]
        if tau.ndim != 2 or len(tau) == 0:
            continue
        onsets = np.flatnonzero((pf != 0) & (np.roll(pf, 1) == 0))
        for on in onsets:
            if on - pre >= 0 and on + post <= len(tau):
                windows.append(tau[on - pre : on + post])
    if not windows:
        return {"window": np.zeros((0, pre + post, 0)), "t": np.arange(-pre, post)}
    return {"window": np.stack(windows), "t": np.arange(-pre, post)}


def tau_summary(traces: list[dict]) -> pd.DataFrame:
    """Per-neuron tau statistics over whole episodes: mean level, temporal
    modulation (CV over time), and perturbation response depth."""
    taus = np.concatenate([tr["tau"] for tr in traces if len(tr["tau"])], axis=0)
    pta = perturbation_triggered_average(traces)
    rows = []
    for i in range(taus.shape[1]):
        row = {
            "neuron": i,
            "tau_mean": float(taus[:, i].mean()),
            "tau_cv": float(taus[:, i].std() / (taus[:, i].mean() + 1e-9)),
        }
        if pta["window"].shape[0] > 0:
            w = pta["window"][:, :, i].mean(axis=0)
            pre_level = w[: 20].mean()
            post_peak = w[25:50]
            row["tau_perturb_delta"] = float(
                post_peak[np.argmax(np.abs(post_peak - pre_level))] - pre_level
            )
        rows.append(row)
    return pd.DataFrame(rows)
