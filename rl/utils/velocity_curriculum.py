"""Episode-wise velocity masking for full-observation recurrent PPO checkpoints."""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper


def velocity_mask_probability(elapsed_steps: int, warmup_steps: int, ramp_steps: int) -> float:
    """Linearly raise the chance of a no-velocity episode from zero to one."""
    if min(elapsed_steps, warmup_steps, ramp_steps) < 0:
        raise ValueError("Velocity curriculum step counts must be non-negative.")
    if elapsed_steps <= warmup_steps:
        return 0.0
    if ramp_steps == 0:
        return 1.0
    return float(np.clip((elapsed_steps - warmup_steps) / ramp_steps, 0.0, 1.0))


class EpisodeVelocityMask(VecEnvWrapper):
    """Zero velocity observations for selected entire episodes without changing shape.

    The figure-eight full-state observation stores translational velocity at
    indices 3:6. The underlying environment still uses the true velocity for
    dynamics and rewards. A new mask is sampled only when an episode resets.
    """

    def __init__(self, venv: VecEnv, *, seed: int, probability: float = 0.0):
        if len(venv.observation_space.shape) != 1 or venv.observation_space.shape[0] < 6:
            raise ValueError("Velocity masking requires a flat full-state observation.")
        super().__init__(venv)
        self._rng = np.random.default_rng(seed)
        self.masked = np.zeros(self.num_envs, dtype=bool)
        self.set_probability(probability)

    def set_probability(self, probability: float) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Velocity mask probability must be in [0, 1].")
        self.probability = float(probability)

    def _mask(self, observations: np.ndarray) -> np.ndarray:
        result = np.asarray(observations).copy()
        result[self.masked, 3:6] = 0.0
        return result

    def reset(self) -> np.ndarray:
        observations = self.venv.reset()
        self.masked = self._rng.random(self.num_envs) < self.probability
        return self._mask(observations)

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        for index in np.flatnonzero(dones):
            terminal = infos[index].get("terminal_observation")
            if terminal is not None and self.masked[index]:
                terminal = np.asarray(terminal).copy()
                terminal[3:6] = 0.0
                infos[index]["terminal_observation"] = terminal
        # VecEnv auto-resets completed episodes before returning observations.
        self.masked[dones] = self._rng.random(int(np.count_nonzero(dones))) < self.probability
        return self._mask(observations), rewards, dones, infos


class VelocityMaskScheduleCallback(BaseCallback):
    """Advance masking by environment transitions in the current training run."""

    def __init__(
        self,
        mask: EpisodeVelocityMask,
        *,
        warmup_steps: int,
        ramp_steps: int,
        offset_steps: int = 0,
    ):
        super().__init__()
        self.mask = mask
        self.warmup_steps = warmup_steps
        self.ramp_steps = ramp_steps
        self.offset_steps = offset_steps
        self._initial_steps = 0
        self.mask.set_probability(
            velocity_mask_probability(offset_steps, warmup_steps, ramp_steps)
        )

    def _on_training_start(self) -> None:
        self._initial_steps = self.model.num_timesteps

    def _on_step(self) -> bool:
        elapsed = self.offset_steps + self.model.num_timesteps - self._initial_steps
        self.mask.set_probability(
            velocity_mask_probability(elapsed, self.warmup_steps, self.ramp_steps)
        )
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/velocity_mask_probability", self.mask.probability)
        self.logger.record("curriculum/velocity_masked_env_fraction", float(np.mean(self.mask.masked)))
