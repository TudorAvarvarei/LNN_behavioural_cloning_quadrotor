"""Observation wrappers implementing the three observability conditions.

All wrappers keep ``info["true_state"]`` intact so experts and evaluation code
always see ground truth regardless of what the policy observes.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FullStateObs(gym.ObservationWrapper):
    """Ground-truth (x, x_dot, theta, theta_dot)."""

    def observation(self, obs):
        return obs.astype(np.float32)


class PartialNoisyObs(gym.ObservationWrapper):
    """Drop theta_dot, add Gaussian sensor noise; optionally also drop x_dot.

    Dropping a variable zeroes it rather than removing the dimension, so the
    same policy input width works across eval-time dropout sweeps.
    """

    def __init__(self, env, noise_std: float = 0.02, drop_theta_dot: bool = True, drop_x_dot: bool = False):
        super().__init__(env)
        self.noise_std = noise_std
        self.drop_theta_dot = drop_theta_dot
        self.drop_x_dot = drop_x_dot
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)

    def observation(self, obs):
        obs = obs.copy().astype(np.float32)
        if self.drop_theta_dot:
            obs[3] = 0.0
        if self.drop_x_dot:
            obs[1] = 0.0
        noise = self.env.unwrapped.np_random.normal(0.0, self.noise_std, size=4)
        mask = np.array(
            [1.0, 0.0 if self.drop_x_dot else 1.0, 1.0, 0.0 if self.drop_theta_dot else 1.0],
            dtype=np.float32,
        )
        return obs + (noise * mask).astype(np.float32)


class PixelObs(gym.ObservationWrapper):
    """Stack of ``n_frames`` grayscale frames, shape (n_frames, 84, 84).

    With n_frames=2 the angular velocity is recoverable only from the frame
    difference — the structural motivation for a conv front-end. n_frames=1 is
    the eval-time ablation where theta_dot is unrecoverable per step.
    """

    def __init__(self, env, n_frames: int = 2):
        super().__init__(env)
        self.n_frames = n_frames
        size = env.unwrapped.render_size
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_frames, size, size), dtype=np.float32)
        self._frames: list[np.ndarray] = []

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        frame = self.env.unwrapped.render()
        self._frames = [frame] * self.n_frames
        return np.stack(self._frames), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(self.env.unwrapped.render())
        self._frames = self._frames[-self.n_frames :]
        return np.stack(self._frames), reward, terminated, truncated, info

    def observation(self, obs):  # pragma: no cover - reset/step handle it
        return np.stack(self._frames)


def make_env(
    obs_type: str,
    seed: int | None = None,
    noise_std: float = 0.02,
    n_frames: int = 2,
    perturb: dict | None = None,
    **env_kwargs,
) -> gym.Env:
    """Factory: one entry point for every grid cell's environment."""
    from .cartpole import ContinuousCartPoleEnv
    from .perturbations import ImpulsePerturbation

    env = ContinuousCartPoleEnv(**env_kwargs)
    if perturb:
        env = ImpulsePerturbation(env, **perturb)
    if obs_type == "full":
        env = FullStateObs(env)
    elif obs_type == "partial":
        env = PartialNoisyObs(env, noise_std=noise_std)
    elif obs_type == "pixel":
        env = PixelObs(env, n_frames=n_frames)
    else:
        raise ValueError(f"unknown obs_type {obs_type!r}")
    if seed is not None:
        env.reset(seed=seed)
    return env
