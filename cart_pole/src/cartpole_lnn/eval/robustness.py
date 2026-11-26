"""Robustness sweeps: (i) sensor noise, (ii) initial-condition shift,
(iii) partial-observability dropout, (iv) impulse magnitude.

Each sweep evaluates a trained policy across a parameter range on freshly
built environments and returns a tidy DataFrame (one row per setting) for
uniform plotting across all grid cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..envs import make_env
from ..envs.observability import PartialNoisyObs, PixelObs
from .rollout import rollout

BASE_PERTURB = {"magnitude": 5.0, "duration": 3, "n_impulses": 2}


def _eval_env(controller, env, n_episodes, seed):
    r = rollout(controller, env, n_episodes=n_episodes, seed=seed)
    row = {f"{k}_mean": v[0] for k, v in r["summary"].items()}
    row.update({f"{k}_std": v[1] for k, v in r["summary"].items()})
    return row


def sweep_sensor_noise(controller, obs_type, n_episodes=20, seed=2000, env_kwargs=None):
    """Gaussian noise on the observation channel appropriate to the condition.

    Vector conditions: additive state-sensor noise. Pixel condition: additive
    per-pixel noise applied via a small wrapper.
    """
    import gymnasium as gym

    class PixelNoise(gym.ObservationWrapper):
        def __init__(self, env, std):
            super().__init__(env)
            self.std = std

        def observation(self, obs):
            noisy = obs + self.env.unwrapped.np_random.normal(0.0, self.std, size=obs.shape)
            return np.clip(noisy, 0.0, 1.0).astype(np.float32)

    rows = []
    ek = {k: v for k, v in (env_kwargs or {}).items() if k != "noise_std"}
    levels = [0.0, 0.02, 0.05, 0.1, 0.2] if obs_type != "pixel" else [0.0, 0.05, 0.1, 0.2, 0.4]
    for std in levels:
        if obs_type == "pixel":
            env = make_env("pixel", perturb=BASE_PERTURB, **ek)
            if std > 0:
                env = PixelNoise(env, std)
        else:
            env = make_env(obs_type, noise_std=std if obs_type == "partial" else 0.0, perturb=BASE_PERTURB, **ek)
            if obs_type == "full" and std > 0:
                env = PartialNoisyObs(env.env if hasattr(env, "env") else env, noise_std=std, drop_theta_dot=False)
        row = {"sweep": "sensor_noise", "value": std}
        row.update(_eval_env(controller, env, n_episodes, seed))
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_init_range(controller, obs_type, n_episodes=20, seed=3000, env_kwargs=None):
    rows = []
    for init_range in [0.05, 0.1, 0.15, 0.2, 0.3]:
        env = make_env(obs_type, perturb=BASE_PERTURB, init_range=init_range, **(env_kwargs or {}))
        row = {"sweep": "init_range", "value": init_range}
        row.update(_eval_env(controller, env, n_episodes, seed))
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_impulse(controller, obs_type, n_episodes=20, seed=4000, env_kwargs=None):
    rows = []
    for mag in [0.0, 2.5, 5.0, 7.5, 10.0, 15.0]:
        perturb = {"magnitude": mag, "duration": 3, "n_impulses": 2}
        env = make_env(obs_type, perturb=perturb if mag > 0 else None, **(env_kwargs or {}))
        row = {"sweep": "impulse", "value": mag}
        row.update(_eval_env(controller, env, n_episodes, seed))
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_dropout(controller, obs_type, n_episodes=20, seed=5000, env_kwargs=None):
    """Partial-observability stress at eval time.

    Vector policies: drop theta_dot, then also x_dot. Pixel policies: repeat
    the current frame (single-frame condition — frame difference removed, so
    theta_dot is unrecoverable from the observation).
    """
    import gymnasium as gym

    rows = []
    if obs_type == "pixel":

        class FrozenStack(gym.ObservationWrapper):
            def observation(self, obs):
                out = obs.copy()
                out[:-1] = obs[-1]  # every slot = newest frame: no motion info
                return out

        for label, wrap in [("stacked_frames", False), ("single_frame", True)]:
            env = make_env("pixel", perturb=BASE_PERTURB, **(env_kwargs or {}))
            if wrap:
                env = FrozenStack(env)
            row = {"sweep": "dropout", "value": label}
            row.update(_eval_env(controller, env, n_episodes, seed))
            rows.append(row)
    else:
        combos = [("none", False, False), ("theta_dot", True, False), ("theta_dot+x_dot", True, True)]
        if obs_type == "partial":
            # partial policies train with theta_dot dropped; "none" would be
            # out-of-distribution in the easy direction, skip it
            combos = combos[1:]
        for label, drop_td, drop_xd in combos:
            base = make_env("full", perturb=BASE_PERTURB, **(env_kwargs or {}))
            env = PartialNoisyObs(base.env, noise_std=0.02, drop_theta_dot=drop_td, drop_x_dot=drop_xd) if (drop_td or drop_xd) else base
            row = {"sweep": "dropout", "value": label}
            row.update(_eval_env(controller, env, n_episodes, seed))
            rows.append(row)
    return pd.DataFrame(rows)


def run_all_sweeps(controller, obs_type, n_episodes=20, env_kwargs=None) -> pd.DataFrame:
    dfs = [
        sweep_sensor_noise(controller, obs_type, n_episodes, env_kwargs=env_kwargs),
        sweep_init_range(controller, obs_type, n_episodes, env_kwargs=env_kwargs),
        sweep_impulse(controller, obs_type, n_episodes, env_kwargs=env_kwargs),
        sweep_dropout(controller, obs_type, n_episodes, env_kwargs=env_kwargs),
    ]
    return pd.concat(dfs, ignore_index=True)
