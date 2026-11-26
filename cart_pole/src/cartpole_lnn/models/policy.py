"""Policy = frontend -> recurrent/feed-forward core -> heads.

One class serves BC (deterministic mean), PPO (Gaussian + value head), and
interpretability (tau/hidden/feature recording), so every grid cell trains and
is analyzed through identical code.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .frontends import make_frontend
from .baselines import make_core


class Policy(nn.Module):
    def __init__(
        self,
        obs_shape: tuple[int, ...],
        act_dim: int = 1,
        frontend: str = "none",
        feat_dim: int = 32,
        units: int = 24,
        motor_units: int = 4,
        cell_type: str = "cfc",
        wiring_type: str = "ncp",
        wiring_seed: int = 22222,
        tau_init: float = 1.0,
        min_tau: float = 0.05,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.frontend = make_frontend(frontend, obs_shape, feat_dim)
        self.core = make_core(
            cell_type,
            self.frontend.out_dim,
            units=units,
            motor_units=motor_units,
            wiring_type=wiring_type,
            seed=wiring_seed,
            tau_init=tau_init,
            min_tau=min_tau,
        )
        self.actor = nn.Linear(self.core.out_dim, act_dim)
        # The critic reads the core representation DETACHED: at this model scale,
        # value-loss gradients through the shared 24-neuron core destroy the
        # actor's representation (verified empirically: PPO plateaus at ~30
        # return with a shared-gradient critic vs >400 detached). Consequence
        # for interpretability: all representation learning in RL cells is
        # attributable to the policy gradient alone, not TD backprop.
        self.critic = nn.Sequential(
            nn.Linear(getattr(self.core, "critic_state_size", self.core.state_size), 64), nn.Tanh(), nn.Linear(64, 1)
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return self.core.initial_state(batch, device)

    def step(self, obs: torch.Tensor, h: torch.Tensor, record: bool = False) -> dict:
        """One control step. obs: (B, *obs_shape)."""
        feat = self.frontend(obs)
        out, h_new, tau = self.core.step(feat, h, record_tau=record)
        critic_state = self.core.critic_features(h_new) if hasattr(self.core, "critic_features") else h_new
        res = {
            "mean": self.actor(out),
            "value": self.critic(critic_state.detach()).squeeze(-1),
            "h": h_new,
        }
        if record:
            res.update({"tau": tau, "features": feat, "core_out": out})
        return res

    def forward_sequence(self, obs_seq: torch.Tensor, h0: torch.Tensor, record: bool = False):
        """obs_seq: (T, B, *obs_shape) -> means (T,B,A), values (T,B), h_T, taus."""
        T = obs_seq.shape[0]
        means, values, taus = [], [], []
        h = h0
        for t in range(T):
            res = self.step(obs_seq[t], h, record=record)
            h = res["h"]
            means.append(res["mean"])
            values.append(res["value"])
            if record and res["tau"] is not None:
                taus.append(res["tau"])
        return (
            torch.stack(means),
            torch.stack(values),
            h,
            torch.stack(taus) if taus else None,
        )

    def dist(self, mean: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(mean, self.log_std.exp())

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, h: torch.Tensor, deterministic: bool = True, record: bool = False):
        """Numpy-in/numpy-out single-env or batched acting for eval and rollouts."""
        device = next(self.parameters()).device
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        squeeze = obs.dim() == len(self.obs_shape)
        if squeeze:
            obs = obs.unsqueeze(0)
        res = self.step(obs, h, record=record)
        action = res["mean"] if deterministic else self.dist(res["mean"]).sample()
        a = action.cpu().numpy()
        return (a[0] if squeeze else a), res

    def param_counts(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {
            "frontend": n(self.frontend),
            "core": n(self.core),
            "heads": n(self.actor) + n(self.critic) + self.log_std.numel(),
            "total": n(self),
        }


def make_policy(obs_shape, cfg: dict) -> Policy:
    policy = Policy(
        obs_shape,
        act_dim=1,
        frontend=cfg.get("frontend", "none"),
        feat_dim=cfg.get("feat_dim", 32),
        units=cfg.get("units", 24),
        motor_units=cfg.get("motor_units", 4),
        cell_type=cfg.get("cell_type", "cfc"),
        wiring_type=cfg.get("wiring_type", "ncp"),
        wiring_seed=cfg.get("wiring_seed", 22222),
        tau_init=float(cfg.get("tau_init", 1.0)),
        min_tau=float(cfg.get("min_tau", 0.05)),
    )
    return policy


# Backwards-compatible public name used by older scripts/checkpoints.
LiquidPolicy = Policy
