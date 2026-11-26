"""Mid-episode impulse disturbances.

Applied as an external force on the cart for a few consecutive steps, at
episode times drawn uniformly from a window. Used both during expert data
collection (so BC data contains recovery behavior) and during robustness
evaluation.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class ImpulsePerturbation(gym.Wrapper):
    def __init__(
        self,
        env,
        magnitude: float = 5.0,
        duration: int = 3,
        n_impulses: int = 2,
        window: tuple[int, int] = (50, 450),
        random_sign: bool = True,
    ):
        super().__init__(env)
        self.magnitude = magnitude
        self.duration = duration
        self.n_impulses = n_impulses
        self.window = window
        self.random_sign = random_sign
        self._schedule: list[tuple[int, float]] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.env.unwrapped.np_random
        starts = rng.integers(self.window[0], self.window[1], size=self.n_impulses)
        signs = rng.choice([-1.0, 1.0], size=self.n_impulses) if self.random_sign else np.ones(self.n_impulses)
        self._schedule = sorted(zip(starts.tolist(), (signs * self.magnitude).tolist()))
        return obs, info

    def step(self, action):
        t = self.env.unwrapped.steps
        force = sum(f for start, f in self._schedule if start <= t < start + self.duration)
        self.env.unwrapped.external_force = force
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["perturb_force"] = force
        return obs, reward, terminated, truncated, info
