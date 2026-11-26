#!/usr/bin/env python
"""Phase 1: extract the concrete closed-loop system from the trained checkpoint.

Produces (saved to analysis/stability/system.npz + system_meta.json):
  - closed-loop fixed point (s*, h*) of the deterministic discrete map, with
    convergence diagnostics (fixed point vs limit cycle)
  - true 28x28 closed-loop Jacobian at the fixed point (includes gate
    gradients, plant nonlinearity) + eigenvalues
  - a frozen-gate closed-loop Jacobian A_cl(g) evaluator, materialized at:
      * prompt-literal uniform vertices g=0, g=1
      * per-layer empirical box corners (2^3)
      * a subsample of empirically observed per-step gate vectors
  - per-neuron empirical gate ranges under nominal and perturbed operation
  - discrete plant Jacobians at theta in {0, +-0.10, +-0.15} and the
    continuous-time (A,B) from the LQR linearization for reference

Timing convention (matches training/eval code exactly):
  h_{k+1} = F(s_k, h_k);  u_k = W_a . motor(h_{k+1}) + b_a;  s_{k+1} = Plant(s_k, u_k)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cartpole_lnn.envs import make_env
from cartpole_lnn.experts.lqr import cartpole_linearization
from cartpole_lnn.models import make_policy
from cartpole_lnn.utils import load_config

CKPT = ROOT / "results/rl_full_direct/seed0/policy.pt"
CFG = ROOT / "configs/rl_full_direct.yaml"
OUT = Path(__file__).resolve().parent
DT = 0.02
TS = 1.0  # CfC elapsed-time per control step, as trained


# ---------------------------------------------------------------- plant (torch)
def plant_step(s: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Differentiable mirror of ContinuousCartPoleEnv._dynamics (semi-implicit
    Euler, dt=0.02) with the env's action clip."""
    x, x_dot, th, th_dot = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    force = 10.0 * torch.clamp(u.squeeze(-1), -1.0, 1.0)
    total_mass, polemass_length, length, masspole, g = 1.1, 0.05, 0.5, 0.1, 9.8
    cos, sin = torch.cos(th), torch.sin(th)
    temp = (force + polemass_length * th_dot**2 * sin) / total_mass
    thacc = (g * sin - cos * temp) / (length * (4.0 / 3.0 - masspole * cos**2 / total_mass))
    xacc = temp - polemass_length * thacc * cos / total_mass
    x_dot_n = x_dot + DT * xacc
    th_dot_n = th_dot + DT * thacc
    return torch.stack([x + DT * x_dot_n, x_dot_n, th + DT * th_dot_n, th_dot + DT * thacc], dim=-1)


# ------------------------------------------------------- controller primitives
def cfc_layer(cell, x_in, hx, frozen_g=None):
    """One CfC layer ("default" mode, no backbone — matches WiredCfCCell).
    frozen_g: tensor of this layer's gates to freeze (LPV scheduling), or None
    to use the true input-dependent gate."""
    x = torch.cat([x_in, hx], -1)
    ff1 = torch.tanh(Fn.linear(x, cell.ff1.weight * cell.sparsity_mask, cell.ff1.bias))
    ff2 = torch.tanh(Fn.linear(x, cell.ff2.weight * cell.sparsity_mask, cell.ff2.bias))
    if frozen_g is None:
        g = torch.sigmoid(cell.time_a(x) * TS + cell.time_b(x))
    else:
        g = frozen_g
    return ff1 * (1.0 - g) + g * ff2, g


def controller_step(policy, s, h, frozen_g=None):
    """h_{k+1}, u_k, per-layer gates. frozen_g: full 24-vector or None."""
    sizes = policy.core.cell.layer_sizes  # [12, 8, 4]
    h_layers = torch.split(h, sizes, -1)
    offs = np.cumsum([0] + sizes)
    inputs = policy.frontend(s.unsqueeze(0)).squeeze(0)
    new_h, gates = [], []
    for i, layer in enumerate(policy.core.cell._layers):
        fg = None if frozen_g is None else frozen_g[offs[i] : offs[i + 1]]
        hi, gi = cfc_layer(layer, inputs, h_layers[i], fg)
        inputs = hi
        new_h.append(hi)
        gates.append(gi if frozen_g is None else gi)
    h_new = torch.cat(new_h, -1)
    u = policy.actor(new_h[-1])  # motor layer output
    return h_new, u, torch.cat(gates, -1)


def closed_loop(policy, z, frozen_g=None):
    s, h = z[:4], z[4:]
    h_new, u, g = controller_step(policy, s, h, frozen_g)
    s_new = plant_step(s, u)
    return torch.cat([s_new, h_new]), u, g


def jac(policy, z0, frozen_g=None):
    f = lambda z: closed_loop(policy, z, frozen_g)[0]
    return torch.autograd.functional.jacobian(f, z0, vectorize=True).numpy()


def main():
    torch.set_default_dtype(torch.float64)
    cfg = load_config(CFG)
    policy = make_policy((4,), cfg)
    policy.load_state_dict(torch.load(CKPT, map_location="cpu"))
    policy.double().eval()
    sizes = policy.core.cell.layer_sizes
    meta = {"checkpoint": str(CKPT.relative_to(ROOT)), "layer_sizes": sizes}

    # ---------------- fixed point of the deterministic closed loop ----------
    z = torch.zeros(28)
    with torch.no_grad():
        traj_tail = []
        for k in range(6000):
            z, u, _ = closed_loop(policy, z)
            if k >= 5900:
                traj_tail.append(z.clone())
        tail = torch.stack(traj_tail)
    drift = (tail[-1] - tail[0]).norm().item()
    osc = (tail - tail.mean(0)).norm(dim=1).max().item()
    meta["fp_tail_drift_100steps"] = drift
    meta["fp_tail_oscillation_radius"] = osc
    z_star = tail.mean(0)

    # Newton polish on r(z) = closed_loop(z) - z
    for _ in range(30):
        zv = z_star.clone().requires_grad_(True)
        r = closed_loop(policy, zv)[0] - zv
        J = torch.autograd.functional.jacobian(lambda w: closed_loop(policy, w)[0] - w, z_star, vectorize=True)
        step = torch.linalg.solve(J, -r.detach())
        z_star = z_star + step
        if step.norm() < 1e-12:
            break
    with torch.no_grad():
        res = (closed_loop(policy, z_star)[0] - z_star).norm().item()
        _, u_star, g_star = closed_loop(policy, z_star)
    meta["fp_newton_residual"] = res
    meta["s_star"] = z_star[:4].tolist()
    meta["u_star"] = float(u_star)
    meta["g_star_minmax"] = [float(g_star.min()), float(g_star.max())]

    # ---------------- true Jacobian at fixed point ---------------------------
    J_true = jac(policy, z_star)
    ev_true = np.linalg.eigvals(J_true)
    meta["rho_J_true"] = float(np.abs(ev_true).max())

    # ---------------- empirical gate ranges from rollouts --------------------
    def rollout_gates(perturb, n_ep, seed):
        env = make_env("full", perturb=perturb, init_range=0.1)
        G, S = [], []
        for ep in range(n_ep):
            obs, info = env.reset(seed=seed + ep)
            h = torch.zeros(24)
            done = False
            while not done:
                s_t = torch.as_tensor(obs, dtype=torch.float64)
                with torch.no_grad():
                    h, u, g = controller_step(policy, s_t, h)
                G.append(g.numpy())
                S.append(obs.copy())
                obs, _, te, tr, info = env.step(np.clip(u.numpy(), -1, 1))
                done = te or tr
        return np.asarray(G), np.asarray(S)

    G_nom, S_nom = rollout_gates(None, 10, 42_000)
    G_pert, S_pert = rollout_gates({"magnitude": 7.5, "duration": 3, "n_impulses": 2}, 20, 43_000)
    G_all = np.concatenate([G_nom, G_pert])
    meta["gate_steps_logged"] = {"nominal": len(G_nom), "perturbed": len(G_pert)}
    meta["theta_range_perturbed"] = [float(S_pert[:, 2].min()), float(S_pert[:, 2].max())]
    g_min, g_max = G_all.min(0), G_all.max(0)
    g_lo_q, g_hi_q = np.quantile(G_all, 0.001, axis=0), np.quantile(G_all, 0.999, axis=0)
    meta["gate_bounds_global"] = [float(g_min.min()), float(g_max.max())]
    # per-layer common bounds (for the 8-corner box)
    offs = np.cumsum([0] + sizes)
    layer_bounds = [[float(g_min[offs[i]:offs[i+1]].min()), float(g_max[offs[i]:offs[i+1]].max())] for i in range(3)]
    meta["gate_bounds_per_layer"] = layer_bounds

    # ---------------- frozen-gate vertex Jacobians ---------------------------
    def A_of_g(gvec):
        return jac(policy, z_star, frozen_g=torch.as_tensor(gvec, dtype=torch.float64))

    A_v0 = A_of_g(np.zeros(24))          # prompt-literal vertex t_interp -> 0
    A_v1 = A_of_g(np.ones(24) - 1e-9)    # prompt-literal vertex t_interp -> 1
    corners = []
    for b0 in range(2):
        for b1 in range(2):
            for b2 in range(2):
                gv = np.empty(24)
                for li, b in enumerate((b0, b1, b2)):
                    gv[offs[li]:offs[li+1]] = layer_bounds[li][b]
                corners.append(A_of_g(gv))
    corners = np.stack(corners)

    # empirically observed gate vectors (subsample, favoring extremes)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(G_all), size=min(400, len(G_all)), replace=False)
    ex = np.unique(np.concatenate([G_all.argmin(0), G_all.argmax(0)]))
    idx = np.unique(np.concatenate([idx, ex]))
    A_obs = np.stack([A_of_g(G_all[i]) for i in idx])
    meta["n_observed_gate_jacobians"] = len(idx)

    # gate at the fixed point vs frozen family sanity: rho of each
    meta["rho_A_v0"] = float(np.abs(np.linalg.eigvals(A_v0)).max())
    meta["rho_A_v1"] = float(np.abs(np.linalg.eigvals(A_v1)).max())
    meta["rho_corners_max"] = float(max(np.abs(np.linalg.eigvals(c)).max() for c in corners))
    meta["rho_A_obs_max"] = float(max(np.abs(np.linalg.eigvals(a)).max() for a in A_obs))

    # ---------------- plant linearizations -----------------------------------
    # discrete Jacobians of the Euler map at frozen (theta, u=u_trim=0) points
    plant_A_d, plant_pts = [], [0.0, 0.10, -0.10, 0.15, -0.15]
    for th in plant_pts:
        s0 = torch.tensor([0.0, 0.0, th, 0.0])
        Ad = torch.autograd.functional.jacobian(lambda s: plant_step(s, torch.zeros(1)), s0, vectorize=True).numpy()
        Bd = torch.autograd.functional.jacobian(lambda uu: plant_step(s0, uu), torch.zeros(1), vectorize=True).numpy().reshape(4, 1)
        plant_A_d.append((Ad, Bd))
    dev = max(np.abs(plant_A_d[i][0] - plant_A_d[0][0]).max() for i in range(1, len(plant_pts)))
    meta["plant_Ad_max_dev_from_upright"] = float(dev)
    env = make_env("full")
    A_ct, B_ct = cartpole_linearization(env)
    meta["plant_ct_eigs"] = sorted(np.linalg.eigvals(A_ct).real.tolist())
    meta["plant_dt_eigs_upright"] = sorted(np.abs(np.linalg.eigvals(plant_A_d[0][0])).tolist())

    np.savez_compressed(
        OUT / "system.npz",
        z_star=z_star.numpy(), J_true=J_true,
        A_v0=A_v0, A_v1=A_v1, corners=corners, A_obs=A_obs,
        G_all_minmax=np.stack([g_min, g_max]), G_all_q=np.stack([g_lo_q, g_hi_q]),
        G_obs=G_all[idx],
        plant_Ad=np.stack([a for a, _ in plant_A_d]), plant_Bd=np.stack([b for _, b in plant_A_d]),
        plant_pts=np.array(plant_pts), A_ct=A_ct, B_ct=B_ct,
    )
    with open(OUT / "system_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    for k, v in meta.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
