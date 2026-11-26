"""Shared rollout machinery for evaluation and interpretability.

Controllers wrap either a learned policy (acting on observations, optionally
with recurrent state) or the LQR expert (acting on ground truth), behind one
interface, so every metric is computed identically for both.
"""

from __future__ import annotations

import numpy as np
import torch


class PolicyController:
    def __init__(self, policy, device, deterministic: bool = True, record: bool = False):
        self.policy = policy.to(device).eval()
        self.device = device
        self.deterministic = deterministic
        self.record = record
        self.h = None
        self.taus: list[np.ndarray] = []
        self.hiddens: list[np.ndarray] = []

    def reset(self):
        self.h = self.policy.initial_state(1, self.device)
        self.taus, self.hiddens = [], []

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        a, res = self.policy.act(obs, self.h, deterministic=self.deterministic, record=self.record)
        self.h = res["h"]
        if self.record:
            if res.get("tau") is not None:
                self.taus.append(res["tau"].squeeze(0).cpu().numpy())
            self.hiddens.append(res["h"].squeeze(0).cpu().numpy())
        return np.clip(a, -1.0, 1.0)


class ExpertController:
    """use_obs=True makes the LQR read the (possibly noisy/partial) 4-dim
    observation instead of ground truth — the classical baseline for the
    robustness sweeps. Ground-truth mode is for data collection."""

    def __init__(self, expert, noise_std: float = 0.0, rng: np.random.Generator | None = None, use_obs: bool = False):
        self.expert = expert
        self.noise_std = noise_std
        self.rng = rng or np.random.default_rng(0)
        self.use_obs = use_obs
        self.taus, self.hiddens = [], []

    def reset(self):
        pass

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        state = obs if (self.use_obs and np.asarray(obs).shape == (4,)) else info["true_state"]
        return self.expert.act(state, noise_std=self.noise_std, rng=self.rng)


def rollout(controller, env, n_episodes: int = 20, seed: int = 1000, record: bool = False) -> dict:
    """Run episodes; returns per-episode metrics and (optionally) full traces."""
    metrics = {"return": [], "length": [], "rms_theta": [], "rms_x": [], "rms_action": []}
    traces = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        controller.reset()
        done = False
        ep_ret = 0.0
        states, actions, perturbs = [], [], []
        while not done:
            action = controller.act(obs, info)
            states.append(info["true_state"])
            actions.append(float(np.asarray(action).ravel()[0]))
            obs, reward, terminated, truncated, info = env.step(action)
            perturbs.append(info.get("perturb_force", 0.0))
            ep_ret += reward
            done = terminated or truncated
        states = np.asarray(states)
        metrics["return"].append(ep_ret)
        metrics["length"].append(len(states))
        metrics["rms_theta"].append(float(np.sqrt(np.mean(states[:, 2] ** 2))))
        metrics["rms_x"].append(float(np.sqrt(np.mean(states[:, 0] ** 2))))
        metrics["rms_action"].append(float(np.sqrt(np.mean(np.square(actions)))))
        if record:
            traces.append(
                {
                    "true_state": states,
                    "action": np.asarray(actions),
                    "perturb_force": np.asarray(perturbs),
                    "tau": np.asarray(getattr(controller, "taus", [])),
                    "hidden": np.asarray(getattr(controller, "hiddens", [])),
                }
            )
    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in metrics.items()}
    return {"metrics": metrics, "summary": summary, "traces": traces}
