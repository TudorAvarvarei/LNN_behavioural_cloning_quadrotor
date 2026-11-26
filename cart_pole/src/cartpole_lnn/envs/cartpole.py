"""Continuous-action cart-pole with classic Barto-Sutton physics.

Action is a force in [-1, 1] scaled by ``force_mag``. The pole starts near
upright (balance task); termination on |theta| > theta_threshold or
|x| > x_threshold. An ``external_force`` attribute lets perturbation wrappers
inject impulse disturbances into the dynamics for exactly one step.
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ContinuousCartPoleEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        force_mag: float = 10.0,
        dt: float = 0.02,
        max_steps: int = 500,
        init_range: float = 0.05,
        theta_threshold: float = 12 * math.pi / 180,
        x_threshold: float = 2.4,
        action_penalty: float = 0.05,
        render_size: int = 84,
    ):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5  # half the pole's length
        self.polemass_length = self.masspole * self.length
        self.force_mag = force_mag
        self.dt = dt
        self.max_steps = max_steps
        self.init_range = init_range
        self.theta_threshold = theta_threshold
        self.x_threshold = x_threshold
        self.action_penalty = action_penalty
        self.render_size = render_size

        high = np.array(
            [self.x_threshold * 2, np.inf, self.theta_threshold * 2, np.inf],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        self.state: np.ndarray | None = None
        self.steps = 0
        self.external_force = 0.0  # set by perturbation wrappers, cleared each step

    def _dynamics(self, state: np.ndarray, force: float) -> np.ndarray:
        x, x_dot, theta, theta_dot = state
        costheta = math.cos(theta)
        sintheta = math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        # semi-implicit Euler: velocities first, then positions
        x_dot = x_dot + self.dt * xacc
        theta_dot = theta_dot + self.dt * thetaacc
        x = x + self.dt * x_dot
        theta = theta + self.dt * theta_dot
        return np.array([x, x_dot, theta, theta_dot], dtype=np.float64)

    def step(self, action):
        a = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        force = a * self.force_mag + self.external_force
        self.external_force = 0.0
        self.state = self._dynamics(self.state, force)
        self.steps += 1

        x, _, theta, _ = self.state
        terminated = bool(abs(theta) > self.theta_threshold or abs(x) > self.x_threshold)
        truncated = self.steps >= self.max_steps
        reward = 0.0 if terminated else 1.0 - self.action_penalty * a**2
        info: dict[str, Any] = {"true_state": self.state.copy(), "action_force": force}
        return self.state.astype(np.float32), reward, terminated, truncated, info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        init_range = (options or {}).get("init_range", self.init_range)
        self.state = self.np_random.uniform(-init_range, init_range, size=(4,))
        self.steps = 0
        self.external_force = 0.0
        return self.state.astype(np.float32), {"true_state": self.state.copy()}

    SUPERSAMPLE = 6  # anti-aliasing factor; see note in render()

    def render(self) -> np.ndarray:
        """Rasterize an 84x84 grayscale frame (float32 in [0, 1]) with numpy.

        Rendered at SUPERSAMPLE x resolution with hard edges, then
        box-downsampled: sub-pixel motion of the pole then shows up as smooth
        intensity changes. This is essential, not cosmetic — per-step pole-tip
        motion during balancing is ~0.5 px per rad/s of theta_dot, so a
        hard-edged 84x84 rasterizer produces pixel-identical consecutive
        frames 94% of the time, silently destroying the velocity signal the
        pixel condition is supposed to carry in frame differences.
        """
        ss = self.SUPERSAMPLE
        size = self.render_size * ss
        img = np.ones((size, size), dtype=np.float32)
        x, _, theta, _ = self.state
        world_width = self.x_threshold * 2
        scale = size / world_width
        cart_y = int(size * 0.75)
        cart_x = size / 2 + x * scale

        # cart: filled rectangle
        cw, ch = int(0.5 * scale), int(0.25 * scale)
        x0, x1 = max(int(cart_x) - cw // 2, 0), min(int(cart_x) + cw // 2, size - 1)
        y0, y1 = cart_y - ch // 2, cart_y + ch // 2
        img[y0:y1, x0 : x1 + 1] = 0.3

        # pole: thick line from cart top, dense samples along its length
        pole_len_px = 2 * self.length * scale * 1.4
        n = max(int(pole_len_px * 3), 2)
        ts = np.linspace(0, 1, n)
        px = cart_x + np.sin(theta) * pole_len_px * ts
        py = cart_y - ch // 2 - np.cos(theta) * pole_len_px * ts
        half_w = ss // 2 + 1
        for dx in range(-half_w, half_w + 1):
            xi = np.clip(np.round(px + dx).astype(int), 0, size - 1)
            yi = np.clip(np.round(py).astype(int), 0, size - 1)
            img[yi, xi] = 0.0
        # box-downsample to render_size
        r = self.render_size
        return img.reshape(r, ss, r, ss).mean(axis=(1, 3))
