"""LQR controller for the cart-pole balance task.

Linearization around the upright equilibrium of the same dynamics implemented
in ``ContinuousCartPoleEnv`` (Barto-Sutton form), continuous-time Riccati via
scipy. The gain matrix K is also the reference for the interpretability
comparison against learned policies' local linearization.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_are


def cartpole_linearization(env) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time A, B around (x=0, x_dot=0, theta=0, theta_dot=0).

    From the Barto-Sutton equations with sin(theta)~theta, cos(theta)~1 and
    dropping quadratic velocity terms:
        thetaacc = (g*theta - F/M) / (l*(4/3 - m/M))
        xacc     = F/M - (m*l/M) * thetaacc
    where M = total mass, m = pole mass, l = half pole length.
    """
    u = env.unwrapped
    g, M, m, length = u.gravity, u.total_mass, u.masspole, u.length
    denom = length * (4.0 / 3.0 - m / M)
    dthetaacc_dtheta = g / denom
    dthetaacc_dF = -1.0 / (M * denom)
    A = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, -(m * length / M) * dthetaacc_dtheta, 0],
            [0, 0, 0, 1],
            [0, 0, dthetaacc_dtheta, 0],
        ],
        dtype=np.float64,
    )
    dxacc_dF = 1.0 / M - (m * length / M) * dthetaacc_dF
    B = np.array([[0], [dxacc_dF], [0], [dthetaacc_dF]], dtype=np.float64)
    return A, B


class LQRExpert:
    """u = -K s, returned as a normalized action in [-1, 1]."""

    def __init__(self, env, Q=None, R=None):
        self.force_mag = env.unwrapped.force_mag
        A, B = cartpole_linearization(env)
        Q = np.diag([2.0, 1.0, 20.0, 2.0]) if Q is None else np.asarray(Q, dtype=np.float64)
        R = np.array([[0.05]]) if R is None else np.asarray(R, dtype=np.float64)
        P = solve_continuous_are(A, B, Q, R)
        self.K = (np.linalg.inv(R) @ B.T @ P).ravel()  # shape (4,)

    def act(self, true_state: np.ndarray, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
        force = -float(self.K @ np.asarray(true_state, dtype=np.float64))
        action = force / self.force_mag
        if noise_std > 0.0 and rng is not None:
            action += float(rng.normal(0.0, noise_std))
        return np.array([np.clip(action, -1.0, 1.0)], dtype=np.float32)
