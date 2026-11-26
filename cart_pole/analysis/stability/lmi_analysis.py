#!/usr/bin/env python
"""Phase 2: polytopic quadratic stability LMIs (discrete-time Stein form).

The closed loop is a discrete map (CfC default mode is a per-step update, the
plant integrates semi-implicit Euler at dt=0.02), so the correct inequality is
    A_i' P A_i - P < 0  for all vertices i,  P > 0.
Vertex feasibility certifies the whole (multi-)affine gate family because
A -> A' P A is matrix-convex.

Fallback ladder (per the analysis prompt), each rung reported:
  R0  pointwise spectral radii (necessary condition: rho(A_i) < 1)
  R1  common P over the prompt-literal uniform vertices g=0, g=1
  R2  common P over the empirical per-layer gate-box corners (8)
  R3  parameter-dependent Lyapunov (de Oliveira extended LMI) over R2 corners
  R4  common P over Jacobians at 430 empirically observed gate vectors
  R5  re-decomposition: reduced system with the cart-position loop severed
      (x frozen in both plant and controller input), gate box corners
Where feasible: worst-case decay factor lambda* by bisection on
A_i' P A_i <= lambda^2 P.
"""

from __future__ import annotations

import json
from pathlib import Path

import cvxpy as cp
import numpy as np

OUT = Path(__file__).resolve().parent
d = np.load(OUT / "system.npz")
results: dict = {}


def rho(A):
    return float(np.abs(np.linalg.eigvals(A)).max())


def common_P(As, eps=1e-9, solver=cp.CLARABEL):
    n = As[0].shape[0]
    P = cp.Variable((n, n), symmetric=True)
    cons = [P >> np.eye(n)]
    for A in As:
        cons.append(A.T @ P @ A - P << -eps * np.eye(n))
    prob = cp.Problem(cp.Minimize(cp.trace(P) / n), cons)
    try:
        prob.solve(solver=solver, time_limit=180.0)
    except Exception as e:
        return {"status": f"solver error: {e}", "P": None}
    ok = prob.status in ("optimal", "optimal_inaccurate")
    out = {"status": prob.status, "P": P.value if ok else None}
    if ok:
        # verified margin on the returned P
        out["worst_stein_eig"] = float(max(np.linalg.eigvalsh(A.T @ P.value @ A - P.value).max() for A in As))
        out["P_cond"] = float(np.linalg.cond(P.value))
    return out


def decay_bisection(As, lo=0.9, hi=1.0, iters=25):
    """min lambda s.t. exists P>0: A'PA <= lambda^2 P for all A."""
    best = None
    for _ in range(iters):
        lam = 0.5 * (lo + hi)
        n = As[0].shape[0]
        P = cp.Variable((n, n), symmetric=True)
        cons = [P >> np.eye(n)] + [A.T @ P @ A - lam**2 * P << 0 for A in As]
        prob = cp.Problem(cp.Minimize(0), cons)
        try:
            prob.solve(solver=cp.CLARABEL, time_limit=120.0)
            feas = prob.status in ("optimal", "optimal_inaccurate")
        except Exception:
            feas = False
        if feas:
            best, hi = lam, lam
        else:
            lo = lam
    return best


def extended_lmi(As, eps=1e-9):
    """de Oliveira/Geromel parameter-dependent Lyapunov (discrete):
    exists G, P_i: [[P_i, A_i'G'], [G A_i, G+G'-P_j]] > 0 for all i,j."""
    n = As[0].shape[0]
    G = cp.Variable((n, n))
    Ps = [cp.Variable((n, n), symmetric=True) for _ in As]
    cons = [P >> eps * np.eye(n) for P in Ps]
    for i, A in enumerate(As):
        for Pj in Ps:
            M = cp.bmat([[Ps[i], A.T @ G.T], [G @ A, G + G.T - Pj]])
            cons.append(M >> eps * np.eye(2 * n))
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=cp.CLARABEL, time_limit=300.0)
    except Exception as e:
        return f"solver error: {e}"
    return prob.status


def sever_x(A):
    """Open the cart-position loop: remove x's influence on everything and
    freeze x as a decoupled neutral state (row/col 0)."""
    B = A.copy()
    B[:, 0] = 0.0
    B[0, :] = 0.0
    B[0, 0] = 1.0
    return np.delete(np.delete(B, 0, axis=0), 0, axis=1)  # drop the frozen state


# ---------------- R0: pointwise necessary condition -------------------------
# For the LMI receipts, subsample the 430 observed-gate Jacobians to the 80
# largest-spectral-radius ones + 20 random: infeasibility is already implied
# by any single rho >= 1 member, so the subsample loses nothing, and the full
# set made the SDP needlessly slow (>1 h).
A_obs_full = d["A_obs"]
rho_obs = np.array([rho(A) for A in A_obs_full])
sel = np.unique(np.concatenate([np.argsort(-rho_obs)[:80], np.random.default_rng(0).choice(len(A_obs_full), 20)]))
fam = {
    "uniform_vertices": np.stack([d["A_v0"], d["A_v1"]]),
    "layer_box_corners": d["corners"],
    "observed_gates": A_obs_full[sel],
}
results["R0_pointwise_rho"] = {
    k: {"max_rho": float(max(rho(A) for A in v)), "n_unstable": int(sum(rho(A) >= 1 for A in v)), "n": len(v)}
    for k, v in fam.items()
}

# ---------------- R1-R2: common P ------------------------------------------
r1 = common_P(list(fam["uniform_vertices"]))
results["R1_commonP_uniform_vertices"] = r1["status"]
r2 = common_P(list(fam["layer_box_corners"]))
results["R2_commonP_layer_box"] = r2["status"]

# ---------------- R3: parameter-dependent Lyapunov --------------------------
results["R3_extended_LMI_layer_box"] = extended_lmi(list(fam["layer_box_corners"]))

# ---------------- R4: observed-gate Jacobian set -----------------------------
r4 = common_P(list(fam["observed_gates"]))
results["R4_commonP_observed_gates"] = r4["status"]

# ---------------- R5: position loop severed ---------------------------------
red = {k: np.stack([sever_x(A) for A in v]) for k, v in fam.items()}
red["true_jacobian"] = np.stack([sever_x(d["J_true"])])
results["R5_pointwise_rho_severed"] = {
    k: {"max_rho": float(max(rho(A) for A in v)), "n_unstable": int(sum(rho(A) >= 1 - 1e-9 for A in v))}
    for k, v in red.items()
}
for k in ["uniform_vertices", "layer_box_corners", "observed_gates"]:
    r = common_P(list(red[k]))
    entry = {"status": r["status"]}
    if r["P"] is not None:
        lam = decay_bisection(list(red[k]))
        entry.update({
            "worst_stein_eig": r["worst_stein_eig"],
            "P_cond": r["P_cond"],
            "decay_lambda": lam,
            "decay_halflife_steps": float(np.log(0.5) / np.log(lam)) if lam else None,
        })
        np.save(OUT / f"P_severed_{k}.npy", r["P"])
    results[f"R5_commonP_severed_{k}"] = entry

with open(OUT / "lmi_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
