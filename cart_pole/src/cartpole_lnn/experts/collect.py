"""Expert rollouts -> BC datasets.

The LQR expert always acts on the true state (from info["true_state"]) while
the recorded observations come from whichever observability wrapper is active.
Demonstration quality is therefore identical across observability conditions;
only what the imitator can see changes.

Saved format (npz): per-episode ragged arrays flattened with an episode index,
observations, expert actions, true states, perturbation forces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..envs import make_env
from .lqr import LQRExpert


def collect_dataset(
    obs_type: str,
    n_episodes: int,
    seed: int,
    out_path: str | Path,
    noise_std_action: float = 0.1,
    init_range: float = 0.1,
    perturb: dict | None = None,
    env_kwargs: dict | None = None,
) -> dict:
    perturb = {"magnitude": 5.0, "duration": 3, "n_impulses": 2} if perturb is None else perturb
    env = make_env(obs_type, perturb=perturb, init_range=init_range, **(env_kwargs or {}))
    expert = LQRExpert(env)
    rng = np.random.default_rng(seed)

    all_obs, all_act, all_state, all_pert, ep_idx = [], [], [], [], []
    ep_lengths = []
    obs, info = env.reset(seed=seed)
    for ep in range(n_episodes):
        if ep > 0:
            obs, info = env.reset()
        done, t = False, 0
        while not done:
            action = expert.act(info["true_state"], noise_std=noise_std_action, rng=rng)
            all_obs.append(obs)
            all_act.append(action)
            all_state.append(info["true_state"])
            ep_idx.append(ep)
            obs, reward, terminated, truncated, info = env.step(action)
            all_pert.append(info.get("perturb_force", 0.0))
            done = terminated or truncated
            t += 1
        ep_lengths.append(t)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=np.asarray(all_obs, dtype=np.float32),
        act=np.asarray(all_act, dtype=np.float32),
        true_state=np.asarray(all_state, dtype=np.float32),
        perturb_force=np.asarray(all_pert, dtype=np.float32),
        ep_idx=np.asarray(ep_idx, dtype=np.int64),
    )
    stats = {
        "episodes": n_episodes,
        "transitions": len(all_obs),
        "mean_ep_len": float(np.mean(ep_lengths)),
        "min_ep_len": int(np.min(ep_lengths)),
        "path": str(out_path),
    }
    return stats
