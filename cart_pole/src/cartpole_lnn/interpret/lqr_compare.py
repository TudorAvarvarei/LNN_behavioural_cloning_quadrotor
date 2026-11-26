"""Does the learned controller locally implement LQR?

For vector-observation policies, the effective instantaneous gain is the
Jacobian of the action w.r.t. the observation, evaluated along a closed-loop
trajectory (hidden state carried, treated as slowly varying). Comparing the
time-averaged gains near the upright equilibrium against the LQR K answers
"is there a regime where the learned controller's local linearization
approximates the optimal linear law?"
"""

from __future__ import annotations

import numpy as np
import torch

from ..envs import make_env
from ..experts.lqr import LQRExpert


def effective_gains_along_rollout(policy, device, obs_type: str = "full", n_episodes: int = 5, seed: int = 9000, env_kwargs: dict | None = None):
    """Returns (gains (T_total, 4), true_states (T_total, 4)).

    gains[t] = -d action_force / d obs  (sign-flipped so it is comparable to
    LQR's u = -K s convention; multiplied by force_mag to be in force units).
    """
    env = make_env(obs_type, perturb={"magnitude": 5.0, "duration": 3, "n_impulses": 2}, **(env_kwargs or {}))
    policy = policy.to(device).eval()
    force_mag = env.unwrapped.force_mag
    gains, states = [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        h = policy.initial_state(1, device)
        done = False
        while not done:
            o = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0).requires_grad_(True)
            res = policy.step(o, h)
            grad = torch.autograd.grad(res["mean"].sum(), o)[0][0].cpu().numpy()
            gains.append(-grad * force_mag)
            states.append(info["true_state"])
            h = res["h"].detach()
            with torch.no_grad():
                a = np.clip(res["mean"].detach().cpu().numpy()[0], -1, 1)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
    return np.asarray(gains), np.asarray(states)


def gain_comparison(policy, device, obs_type: str = "full", env_kwargs: dict | None = None) -> dict:
    gains, states = effective_gains_along_rollout(policy, device, obs_type, env_kwargs=env_kwargs)
    env = make_env("full")
    K = LQRExpert(env).K
    near_upright = (np.abs(states[:, 2]) < 0.03) & (np.abs(states[:, 3]) < 0.2)
    g_near = gains[near_upright] if near_upright.any() else gains
    mean_g = g_near.mean(axis=0)
    cos = float(np.dot(mean_g, K) / (np.linalg.norm(mean_g) * np.linalg.norm(K) + 1e-12))
    return {
        "lqr_K": K.tolist(),
        "learned_gain_mean": mean_g.tolist(),
        "learned_gain_std": g_near.std(axis=0).tolist(),
        "cosine_similarity": cos,
        "gain_ratio": (mean_g / K).tolist(),
        "n_samples_near_upright": int(near_upright.sum()),
        "gains_all": gains,
        "states_all": states,
    }
