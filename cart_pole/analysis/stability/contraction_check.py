#!/usr/bin/env python
"""Phase 3: contraction cross-check on the true nonlinear closed loop.

Where Phase 2 froze the gate as an exogenous LPV parameter, here the gate
stays endogenous: we compute the TRUE Jacobian J(z_t) of the closed-loop map
(plant nonlinearity + controller + gate gradients + action clip) via autograd
at states visited by actual nominal and perturbed rollouts, then:

  1. try to find a common metric P: J(z_t)' P J(z_t) - P < 0 for all logged
     states (a discrete contraction certificate over the sampled tube);
  2. report the pointwise spectral radii and, with the found P, the
     per-state contraction margin along trajectories;
  3. timescale separation: controller tau distribution vs plant timescales,
     to judge whether a quasi-static (network-as-static-map) reduction would
     have been defensible.

Figures -> report/figures/stability/, numbers -> contraction_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cvxpy as cp
from extract_system import CFG, CKPT, closed_loop, controller_step, jac
from cartpole_lnn.envs import make_env
from cartpole_lnn.models import make_policy
from cartpole_lnn.utils import load_config

OUT = Path(__file__).resolve().parent
FIG = ROOT / "report" / "figures" / "stability"
FIG.mkdir(parents=True, exist_ok=True)
results: dict = {}


def main():
    torch.set_default_dtype(torch.float64)
    policy = make_policy((4,), load_config(CFG))
    policy.load_state_dict(torch.load(CKPT, map_location="cpu"))
    policy.double().eval()
    d = np.load(OUT / "system.npz")

    # ---------------- collect true Jacobians along rollouts ------------------
    def rollout_jacobians(perturb, n_ep, seed, stride):
        env = make_env("full", perturb=perturb, init_range=0.1)
        Js, Zs, us, taus = [], [], [], []
        for ep in range(n_ep):
            obs, info = env.reset(seed=seed + ep)
            h = torch.zeros(24)
            done, t = False, 0
            while not done:
                s_t = torch.as_tensor(obs, dtype=torch.float64)
                z = torch.cat([s_t, h])
                with torch.no_grad():
                    h_next, u, g = controller_step(policy, s_t, h)
                if t % stride == 0:
                    Js.append(jac(policy, z))
                    Zs.append(z.numpy())
                    us.append(float(u))
                h = h_next
                taus.append((-1.0 / np.log(1 - np.clip(g.numpy(), 1e-9, 1 - 1e-9))))
                obs, _, te, tr, info = env.step(np.clip(u.numpy(), -1, 1))
                done = te or tr
                t += 1
        return np.stack(Js), np.stack(Zs), np.array(us), np.concatenate(taus).reshape(-1, 24)

    J_nom, Z_nom, u_nom, tau_nom = rollout_jacobians(None, 4, 52_000, stride=25)
    J_pert, Z_pert, u_pert, tau_pert = rollout_jacobians({"magnitude": 7.5, "duration": 3, "n_impulses": 2}, 8, 53_000, stride=10)
    J_all = np.concatenate([J_nom, J_pert, d["J_true"][None]])
    u_all = np.concatenate([u_nom, u_pert, [0.0]])
    sat = np.abs(u_all) >= 0.999
    results["n_jacobians"] = {"nominal": len(J_nom), "perturbed": len(J_pert), "saturated": int(sat.sum())}
    rhos = np.array([np.abs(np.linalg.eigvals(J)).max() for J in J_all])
    results["pointwise_rho"] = {"max": float(rhos.max()), "mean": float(rhos.mean()), "n_ge_1": int((rhos >= 1).sum())}
    results["rho_ge_1_saturation_overlap"] = {
        "n_expanding": int((rhos >= 1).sum()),
        "n_expanding_and_saturated": int(((rhos >= 1) & sat).sum()),
        "max_rho_unsaturated": float(rhos[~sat].max()),
        "max_rho_saturated": float(rhos[sat].max()) if sat.any() else None,
    }

    # ---------------- common contraction metric, partitioned by saturation ---
    n = 28

    def contraction_lmi(Js):
        P = cp.Variable((n, n), symmetric=True)
        cons = [P >> np.eye(n)] + [J.T @ P @ J - P << -1e-9 * np.eye(n) for J in Js]
        prob = cp.Problem(cp.Minimize(cp.trace(P) / n), cons)
        prob.solve(solver=cp.CLARABEL)
        return prob.status, (P.value if prob.status in ("optimal", "optimal_inaccurate") else None)

    st_nom, _ = contraction_lmi(list(J_nom) + [d["J_true"]])
    results["contraction_LMI_nominal_only"] = st_nom
    st_unsat, P_unsat = contraction_lmi(list(J_all[~sat]))
    results["contraction_LMI_unsaturated"] = st_unsat
    st_all, P_all = contraction_lmi(list(J_all))
    results["contraction_LMI_all"] = st_all

    # mode content of the expanding states: is it the position mode again?
    exp_idx = np.flatnonzero(rhos >= 1)
    mass = []
    for i in exp_idx:
        w, V = np.linalg.eig(J_all[i])
        v = np.abs(V[:, np.argmax(np.abs(w))])
        v = v / v.sum()
        mass.append([v[0], v[1], v[2], v[3], v[4:].sum()])
    if len(mass):
        m = np.mean(mass, axis=0)
        results["expanding_mode_mass_mean"] = {"x": float(m[0]), "x_dot": float(m[1]), "theta": float(m[2]), "theta_dot": float(m[3]), "h": float(m[4])}

    # pole-balance subsystem: position loop severed (as Phase 2 R5)
    def sever_x(A):
        B = A.copy()
        B[:, 0] = 0.0
        B[0, :] = 0.0
        B[0, 0] = 1.0
        return np.delete(np.delete(B, 0, 0), 0, 1)

    J_sev = np.stack([sever_x(J) for J in J_all])
    rho_sev = np.array([np.abs(np.linalg.eigvals(J)).max() for J in J_sev])
    results["severed_pointwise_rho"] = {"max": float(rho_sev.max()), "n_ge_1": int((rho_sev >= 1).sum())}
    n = 27
    st_sev, P_sev = contraction_lmi(list(J_sev))
    results["contraction_LMI_severed"] = st_sev
    if P_sev is not None:
        np.save(OUT / "P_contraction_severed.npy", P_sev)
        L = np.linalg.cholesky(P_sev)
        Li = np.linalg.inv(L)
        lam_sev = np.array([np.linalg.norm(L.T @ J @ Li.T, 2) for J in J_sev])
        results["severed_contraction_factor"] = {"max": float(lam_sev.max()), "mean": float(lam_sev.mean())}
        results["severed_P_cond"] = float(np.linalg.cond(P_sev))

    # finite-time contraction of the FULL system: windowed Jacobian products
    # along contiguous perturbed episodes (stride=1 re-collection, 2 episodes)
    env = make_env("full", perturb={"magnitude": 7.5, "duration": 3, "n_impulses": 2}, init_range=0.1)
    win_stats = []
    for ep in range(2):
        obs, info = env.reset(seed=61_000 + ep)
        h = torch.zeros(24)
        Js_ep = []
        done = False
        while not done and len(Js_ep) < 400:
            s_t = torch.as_tensor(obs, dtype=torch.float64)
            Js_ep.append(jac(policy, torch.cat([s_t, h])))
            with torch.no_grad():
                h, u, _ = controller_step(policy, s_t, h)
            obs, _, te, tr, info = env.step(np.clip(u.numpy(), -1, 1))
            done = te or tr
        for W in (25, 50, 100):
            for start in range(0, len(Js_ep) - W, W // 2):
                Pr = np.eye(28)
                for J in Js_ep[start : start + W]:
                    Pr = J @ Pr
                win_stats.append({"W": W, "rho_avg": float(np.abs(np.linalg.eigvals(Pr)).max() ** (1.0 / W))})
    import pandas as pd

    wdf = pd.DataFrame(win_stats)
    results["windowed_products_rho_per_step"] = {
        int(W): {"max": float(g["rho_avg"].max()), "mean": float(g["rho_avg"].mean())}
        for W, g in wdf.groupby("W")
    }

    # -------- figure: severed-metric contraction factors + eigenvalue map ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    k = len(J_nom)
    if P_sev is not None:
        idx_all = np.arange(len(J_sev) - 1)
        ax[0].plot(idx_all[:k], lam_sev[:k], "o", ms=3, label="nominal states", color="tab:blue")
        ax[0].plot(idx_all[k:], lam_sev[k:-1], "o", ms=3, label="perturbed states", color="tab:orange")
        ax[0].axhline(1.0, color="k", lw=1, ls="--")
        ax[0].set_xlabel("sampled state index")
        ax[0].set_ylabel(r"$\|J_{sev}(z)\|_P$")
        ax[0].set_title("Pole-balance subsystem: contraction factor in common P")
        ax[0].legend(fontsize=8)
    else:
        ax[0].plot(rhos, "o", ms=3)
        ax[0].axhline(1.0, color="k", lw=1, ls="--")
        ax[0].set_ylabel("spectral radius of true J(z)")
        ax[0].set_title("Pointwise spectral radii along trajectories")
    for J, c, lab in [(d["A_v0"], "tab:red", "frozen g=0"), (d["A_v1"], "tab:purple", "frozen g=1"), (d["J_true"], "tab:green", "true J at eq.")]:
        ev = np.linalg.eigvals(J)
        ax[1].plot(ev.real, ev.imag, "o", ms=4, color=c, label=lab, alpha=0.7)
    th = np.linspace(0, 2 * np.pi, 200)
    ax[1].plot(np.cos(th), np.sin(th), "k-", lw=0.8)
    ax[1].set_xlim(0.55, 1.1)
    ax[1].set_ylim(-0.35, 0.35)
    ax[1].set_title("Closed-loop eigenvalues: frozen-gate vs true Jacobian")
    ax[1].legend(fontsize=8)
    ax[1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG / "contraction_margins.png", dpi=150)

    # ---------------- timescale separation -----------------------------------
    tau_all = np.concatenate([tau_nom, tau_pert])  # steps
    plant_pole_hz = 3.9719  # rad/s, unstable CT pole from Phase 1
    plant_tc_steps = 1.0 / plant_pole_hz / 0.02
    results["timescale"] = {
        "plant_unstable_pole_rad_s": plant_pole_hz,
        "plant_timeconstant_steps": plant_tc_steps,
        "tau_median_steps": float(np.median(tau_all)),
        "tau_p90_steps": float(np.quantile(tau_all, 0.90)),
        "tau_max_steps": float(tau_all.max()),
        "frac_neurons_slower_than_plant": float((np.median(tau_all, axis=0) > plant_tc_steps).mean()),
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    med = np.median(tau_all, axis=0)
    q10, q90 = np.quantile(tau_all, 0.1, axis=0), np.quantile(tau_all, 0.9, axis=0)
    order = np.argsort(med)
    ax.errorbar(range(24), med[order], yerr=[med[order] - q10[order], q90[order] - med[order]], fmt="o", ms=4, capsize=2)
    ax.axhline(plant_tc_steps, color="tab:red", ls="--", label=f"plant unstable pole ({plant_tc_steps:.1f} steps)")
    ax.set_yscale("log")
    ax.set_xlabel("neuron (sorted by median tau)")
    ax.set_ylabel("tau (steps)")
    ax.set_title("Controller time constants vs plant timescale (rl_full_direct/seed0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "timescale_separation.png", dpi=150)

    with open(OUT / "contraction_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
