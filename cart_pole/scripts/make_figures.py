#!/usr/bin/env python
"""Cross-cell figures + summary tables from results/.

Outputs to report/figures/:
  grid_performance.png      bar chart: return per cell (mean +/- std over seeds)
  core_comparison.png       controlled CfC/LTC/CT-RNN/RNN/MLP/GRU/LSTM comparison
  convfree_rl_comparison.png raw-vision RL core comparison (no CNN)
  learning_curves.png       BC loss + RL return curves per condition
  robustness_*.png          degradation curves per sweep, BC vs RL overlaid
  tau_perturbation.png      perturbation-triggered tau averages, BC vs RL
  tau_traces_example.png    tau heatmap + state trace for headline cells
  saliency.png              per-frame saliency maps for pixel cells
  probes.png                linear-probe R^2 (theta_dot decodability) matrix
  gains.png                 learned local gains vs LQR K
  sample_efficiency.png     BC return vs dataset size
And report/summary.csv with one row per (cell, seed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CELLS_MAIN = [
    "bc_full_direct", "bc_partial_direct", "bc_pixel_cnn", "bc_pixel_direct", "bc_pixel_mlp",
    "rl_full_direct", "rl_partial_direct", "rl_pixel_cnn", "rl_pixel_direct", "rl_pixel_mlp",
]
CELLS_ABL = [
    "bc_pixel_cnn_fcwiring", "rl_pixel_cnn_fcwiring",
    "bc_pixel_cnn_ltc", "rl_pixel_cnn_ltc",
    "bc_pixel_cnn_ltc_fcwiring", "rl_pixel_cnn_ltc_fcwiring",
    "bc_full_direct_fcwiring", "rl_full_direct_fcwiring",
    "bc_partial_direct_fcwiring", "rl_partial_direct_fcwiring",
    "bc_full_direct_ltc_fcwiring", "rl_full_direct_ltc_fcwiring",
    "bc_partial_direct_ltc_fcwiring", "rl_partial_direct_ltc_fcwiring",
]
CELLS_BASELINES = [
    f"{paradigm}_{condition}_{core}"
    for core in ("ctrnn", "rnn", "mlp", "gru", "lstm")
    for paradigm in ("bc", "rl")
    for condition in ("full_direct", "partial_direct", "pixel_cnn")
]
CELLS_CONVFREE_RL = [
    "rl_pixel_direct_fcwiring",
    "rl_pixel_direct_ltc_fcwiring",
    "rl_pixel_direct_ctrnn",
    "rl_pixel_direct_rnn",
    "rl_pixel_direct_mlp",
    "rl_pixel_direct_gru",
    "rl_pixel_direct_lstm",
]
ALL_CELLS = CELLS_MAIN + CELLS_ABL + CELLS_BASELINES + CELLS_CONVFREE_RL
CORE_COMPARISON_CELLS = [
    f"{paradigm}_{condition}{suffix}"
    for paradigm in ("bc", "rl")
    for condition in ("full_direct", "partial_direct", "pixel_cnn")
    for suffix in ("_fcwiring", "_ltc_fcwiring")
] + CELLS_BASELINES
PIXEL_TRIO = ["pixel_cnn", "pixel_direct", "pixel_mlp"]
COLORS = {"bc": "tab:orange", "rl": "tab:blue", "lqr": "k"}


def runs_of(cell, include_subsampled=False):
    d = RES / cell
    if not d.exists():
        return []
    out = []
    for r in sorted(d.iterdir()):
        if not (r / "performance.json").exists():
            continue
        if not include_subsampled and "_n" in r.name:
            continue
        out.append(r)
    return out


def load_summary() -> pd.DataFrame:
    rows = []
    for cell in ALL_CELLS:
        for r in runs_of(cell, include_subsampled=True):
            perf = json.load(open(r / "performance.json"))
            meta = json.load(open(r / "meta.json"))
            row = {
                "cell": cell,
                "tag": r.name,
                "seed": int(r.name.split("seed")[1].split("_")[0]),
                "n_data": int(r.name.split("_n")[1]) if "_n" in r.name else None,
                "paradigm": cell.split("_")[0],
                "core": meta["cfg"].get("cell_type", "cfc"),
                "wiring_type": meta["cfg"].get("wiring_type", "dense"),
                "obs_type": meta["cfg"]["obs_type"],
                "return": perf["return"][0],
                "length": perf["length"][0],
                "rms_theta": perf["rms_theta"][0],
                "params_total": meta["param_counts"]["total"],
                "params_frontend": meta["param_counts"]["frontend"],
            }
            if (r / "probes.json").exists():
                probes = json.load(open(r / "probes.json"))
                for k, v in probes.get("frontend_r2", {}).items():
                    row[f"front_r2_{k}"] = v
                for k, v in probes.get("hidden_r2", {}).items():
                    row[f"hid_r2_{k}"] = v
            if (r / "lqr_compare.json").exists():
                row["lqr_cos"] = json.load(open(r / "lqr_compare.json"))["cosine_similarity"]
            rows.append(row)
    return pd.DataFrame(rows)


def fig_grid_performance(df):
    d = df[df.n_data.isna()]
    agg = d.groupby("cell")["return"].agg(["mean", "std"]).reindex(ALL_CELLS).dropna()
    fig, ax = plt.subplots(figsize=(max(11, 0.38 * len(agg)), 5.2))
    colors = [COLORS[c.split("_")[0]] for c in agg.index]
    ax.bar(range(len(agg)), agg["mean"], yerr=agg["std"], color=colors, alpha=0.85, capsize=3)
    ax.axhline(499.9, color="k", ls="--", lw=1, label="LQR expert (full state)")
    ax.set_xticks(range(len(agg)))
    ax.set_xticklabels([c.replace("_", "\n", 1) for c in agg.index], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("return (perturbed eval)")
    ax.set_title("Grid performance: mean return ± std over seeds (500 = perfect)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "grid_performance.png", dpi=150)
    plt.close(fig)


def fig_core_comparison(df):
    """Focused factorial view holding the frontend and dense wiring constant."""
    d = df[df.n_data.isna() & df.cell.isin(CORE_COMPARISON_CELLS)].copy()
    if d.empty:
        return
    labels = {"cfc": "CfC-FC", "ltc": "LTC-FC", "ctrnn": "CT-RNN", "rnn": "RNN", "mlp": "MLP",
              "gru": "GRU", "lstm": "LSTM"}
    order = list(labels)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for row, paradigm in enumerate(("bc", "rl")):
        for col, obs_type in enumerate(("full", "partial", "pixel")):
            ax = axes[row, col]
            dd = d[(d.paradigm == paradigm) & (d.obs_type == obs_type)]
            agg = dd.groupby("core")["return"].agg(["mean", "std"]).reindex(order)
            present = agg["mean"].notna()
            x = np.arange(len(order))[present]
            palette = np.asarray(["tab:purple", "tab:green", "tab:red", "tab:blue", "tab:gray",
                                  "tab:orange", "tab:brown"])
            ax.bar(x, agg.loc[present, "mean"], yerr=agg.loc[present, "std"].fillna(0), capsize=3,
                   color=palette[present.to_numpy()])
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([labels[k] for k in order], rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{paradigm.upper()} · {obs_type}")
            if col == 0:
                ax.set_ylabel("return")
            ax.set_ylim(bottom=0)
    fig.suptitle("Dynamics ablation (same observation frontend; fully connected cores)")
    fig.tight_layout()
    fig.savefig(FIG / "core_comparison.png", dpi=150)
    plt.close(fig)


def fig_convfree_rl_comparison(df):
    """Compare RL cores receiving exactly the same flattened frame stack."""
    cells = ["rl_pixel_direct"] + CELLS_CONVFREE_RL
    d = df[df.n_data.isna() & df.cell.isin(cells)].copy()
    if d.empty:
        return
    labels = {
        "rl_pixel_direct": "CfC-NCP",
        "rl_pixel_direct_fcwiring": "CfC-FC",
        "rl_pixel_direct_ltc_fcwiring": "LTC-FC",
        "rl_pixel_direct_ctrnn": "CT-RNN",
        "rl_pixel_direct_rnn": "RNN",
        "rl_pixel_direct_mlp": "MLP",
        "rl_pixel_direct_gru": "GRU",
        "rl_pixel_direct_lstm": "LSTM",
    }
    agg = d.groupby("cell")["return"].agg(["mean", "std"]).reindex(cells)
    present = agg["mean"].notna()
    x = np.arange(len(cells))[present]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x, agg.loc[present, "mean"], yerr=agg.loc[present, "std"].fillna(0),
           color="tab:blue", alpha=0.85, capsize=3)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([labels[c] for c in cells], rotation=30, ha="right")
    ax.set_ylabel("return")
    ax.set_ylim(bottom=0)
    ax.set_title("RL from raw frame stacks: no convolutional preprocessing")
    fig.tight_layout()
    fig.savefig(FIG / "convfree_rl_comparison.png", dpi=150)
    plt.close(fig)


def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    comparison_cells = CELLS_MAIN + CELLS_BASELINES + CELLS_CONVFREE_RL
    for cell in [c for c in comparison_cells if c.startswith("rl_")]:
        curves = []
        for r in runs_of(cell):
            h = json.load(open(r / "history.json"))
            curves.append((h["steps"], h["mean_return"]))
        if not curves:
            continue
        L = min(len(c[1]) for c in curves)
        steps = curves[0][0][:L]
        arr = np.array([c[1][:L] for c in curves])
        ls = {"full": "-", "partial": "--", "pixel": ":"}[cell.split("_")[1]]
        axes[0].plot(steps, arr.mean(0), ls, label=cell[3:])
        axes[0].fill_between(steps, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), alpha=0.15)
    axes[0].set_xlabel("env steps")
    axes[0].set_ylabel("mean episode return")
    axes[0].set_title("RL learning curves")
    axes[0].legend(fontsize=8)
    for cell in [c for c in comparison_cells if c.startswith("bc_")]:
        curves = []
        for r in runs_of(cell):
            h = json.load(open(r / "history.json"))
            curves.append((h["step"], h["val_loss"]))
        if not curves:
            continue
        L = min(len(c[1]) for c in curves)
        arr = np.array([c[1][:L] for c in curves])
        axes[1].semilogy(curves[0][0][:L], arr.mean(0), label=cell[3:])
    axes[1].set_xlabel("BPTT steps")
    axes[1].set_ylabel("val MSE")
    axes[1].set_title("BC validation loss")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=150)
    plt.close(fig)


def fig_robustness():
    for sweep in ["sensor_noise", "init_range", "impulse", "dropout"]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        xt_labels = None
        for cell in CELLS_MAIN + CELLS_BASELINES + CELLS_CONVFREE_RL:
            dfs = []
            for r in runs_of(cell):
                df = pd.read_csv(r / "robustness.csv")
                dfs.append(df[df.sweep == sweep][["value", "return_mean"]])
            if not dfs:
                continue
            cat = pd.concat(dfs).groupby("value", sort=False)["return_mean"].agg(["mean", "std"])
            paradigm = cell.split("_")[0]
            ls = {"full": "-", "partial": "--", "pixel": ":"}[cell.split("_")[1]]
            core = cell.rsplit("_", 1)[-1] if cell in CELLS_BASELINES else "cfc"
            marker = {"cfc": "o", "ctrnn": "s", "rnn": "^", "mlp": "D", "gru": "P", "lstm": "X"}[core]
            if sweep == "dropout":
                x = range(len(cat))
                xt_labels = list(cat.index)
            else:
                x = [float(v) for v in cat.index]
            ax.errorbar(x, cat["mean"], yerr=cat["std"], label=cell, color=COLORS[paradigm],
                        ls=ls, marker=marker, ms=4, capsize=2, alpha=0.8)
        # LQR reference
        lqr_f = RES / "lqr_baseline" / "robustness.csv"
        if lqr_f.exists():
            df = pd.read_csv(lqr_f)
            d = df[df.sweep == sweep]
            x = range(len(d)) if sweep == "dropout" else d.value.astype(float)
            ax.plot(x, d.return_mean, "k--", lw=1.5, label="LQR (obs-based)")
        if sweep == "dropout" and xt_labels:
            ax.set_xticks(range(len(xt_labels)))
            ax.set_xticklabels(xt_labels, fontsize=8)
        ax.set_xlabel(sweep)
        ax.set_ylabel("return")
        ax.set_title(f"Robustness: {sweep}")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(FIG / f"robustness_{sweep}.png", dpi=150)
        plt.close(fig)


def fig_tau():
    # perturbation-triggered average, BC vs RL, per architecture (pixel + full)
    pairs = [("bc_pixel_cnn_fcwiring", "rl_pixel_cnn_fcwiring"),
             ("bc_full_direct_fcwiring", "rl_full_direct_fcwiring"),
             ("bc_pixel_cnn_ctrnn", "rl_pixel_cnn_ctrnn"),
             ("bc_full_direct_ctrnn", "rl_full_direct_ctrnn")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 3.6), sharey=False)
    for ax, (bcell, rcell) in zip(axes, pairs):
        for cell in (bcell, rcell):
            wins = []
            for r in runs_of(cell):
                f = r / "tau_traces.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                if z["window"].shape[0] > 0:
                    wins.append(z["window"].mean(axis=0))  # (T, n) event-avg per run
                t = z["t"]
            if not wins:
                continue
            w = np.stack(wins)  # (runs, T, n)
            # normalize each neuron by its pre-perturbation level, then average
            base = w[:, :20, :].mean(axis=1, keepdims=True)
            rel = (w / (base + 1e-9)).mean(axis=(0, 2))
            sd = (w / (base + 1e-9)).mean(axis=2).std(axis=0)
            c = COLORS[cell.split("_")[0]]
            ax.plot(t, rel, color=c, label=cell.split("_")[0].upper())
            ax.fill_between(t, rel - sd, rel + sd, color=c, alpha=0.15)
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_title(bcell[3:], fontsize=10)
        ax.set_xlabel("steps from impulse")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    axes[0].set_ylabel("tau / pre-impulse tau")
    fig.suptitle("Perturbation-triggered effective time constants (mean over neurons, seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "tau_perturbation.png", dpi=150)
    plt.close(fig)

    # example heatmap: one episode, headline cells
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for row, cell in enumerate(["bc_pixel_cnn", "rl_pixel_cnn"]):
        runs = runs_of(cell)
        if not runs:
            continue
        z = np.load(runs[0] / "tau_traces.npz")
        tau, st, pf = z["tau_ep0"], z["state_ep0"], z["perturb_ep0"]
        im = axes[row, 0].imshow(np.log10(tau.T), aspect="auto", cmap="magma", interpolation="nearest")
        axes[row, 0].set_ylabel(f"{cell}\nneuron")
        plt.colorbar(im, ax=axes[row, 0], label="log10 tau (steps)")
        axes[row, 1].plot(st[:, 2], label="theta", lw=1)
        axes[row, 1].plot(st[:, 3] / 5, label="theta_dot/5", lw=1)
        pp = np.flatnonzero(pf != 0)
        for p in pp:
            axes[row, 1].axvline(p, color="r", alpha=0.3, lw=0.8)
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].set_ylabel("state")
    axes[1, 0].set_xlabel("step")
    axes[1, 1].set_xlabel("step (red = impulse)")
    fig.suptitle("tau over one episode: BC vs RL pixel-CNN")
    fig.tight_layout()
    fig.savefig(FIG / "tau_traces_example.png", dpi=150)
    plt.close(fig)


def fig_saliency():
    cells = [f"{p}_{a}" for a in PIXEL_TRIO for p in ("bc", "rl")]
    cells += [
        f"{p}_pixel_cnn_{core}"
        for core in ("ctrnn", "rnn", "mlp", "gru", "lstm")
        for p in ("bc", "rl")
    ]
    cells += CELLS_CONVFREE_RL
    cells = list(dict.fromkeys(cells))
    have = [c for c in cells if runs_of(c) and (runs_of(c)[0] / "saliency.npz").exists()]
    if not have:
        return
    fig, axes = plt.subplots(len(have), 3, figsize=(9, 2.6 * len(have)))
    axes = np.atleast_2d(axes)
    for i, cell in enumerate(have):
        z = np.load(runs_of(cell)[0] / "saliency.npz")
        sal, signed = z["abs"], z["signed"]
        vmax = np.abs(signed).max() + 1e-12
        axes[i, 0].imshow(sal[0], cmap="magma")
        axes[i, 0].set_ylabel(cell, fontsize=9)
        axes[i, 0].set_title("|grad| frame t-1" if i == 0 else "")
        axes[i, 1].imshow(sal[1], cmap="magma")
        axes[i, 1].set_title("|grad| frame t" if i == 0 else "")
        axes[i, 2].imshow(signed[1] - signed[0], cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axes[i, 2].set_title("signed grad: frame t minus t-1" if i == 0 else "")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Action saliency: is the input read as a temporal difference?")
    fig.tight_layout()
    fig.savefig(FIG / "saliency.png", dpi=150)
    plt.close(fig)


def fig_probes(df):
    d = df[df.n_data.isna()]
    cols = ["front_r2_theta_dot", "hid_r2_theta_dot", "front_r2_theta", "hid_r2_theta"]
    agg = d.groupby("cell")[cols].mean().reindex(
        [c for c in CELLS_MAIN + CELLS_BASELINES + CELLS_CONVFREE_RL if "pixel" in c]
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(agg.values.astype(float).clip(0, 1), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["frontend:θ̇", "hidden:θ̇", "frontend:θ", "hidden:θ"], fontsize=9)
    ax.set_yticks(range(len(agg)))
    ax.set_yticklabels(agg.index, fontsize=9)
    for i in range(agg.shape[0]):
        for j in range(agg.shape[1]):
            v = agg.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="w" if v < 0.6 else "k", fontsize=9)
    plt.colorbar(im, label="held-out R²")
    ax.set_title("Linear decodability of state from learned representations (pixel cells)")
    fig.tight_layout()
    fig.savefig(FIG / "probes.png", dpi=150)
    plt.close(fig)


def fig_gains():
    from math import isnan

    cells = ["bc_full_direct", "rl_full_direct", "bc_partial_direct", "rl_partial_direct"]
    cells += [c for c in CELLS_BASELINES if "pixel" not in c]
    labels = ["x", "x_dot", "theta", "theta_dot"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = min(0.18, 0.8 / max(len(cells), 1))
    K = None
    for i, cell in enumerate(cells):
        gs = []
        for r in runs_of(cell):
            f = r / "lqr_compare.json"
            if f.exists():
                d = json.load(open(f))
                gs.append(d["learned_gain_mean"])
                K = d["lqr_K"]
        if not gs:
            continue
        gs = np.array(gs)
        ax.bar(np.arange(4) + (i - (len(cells) - 1) / 2) * width, gs.mean(0), width,
               yerr=gs.std(0), label=cell, capsize=2,
               color=COLORS[cell.split("_")[0]], alpha=0.5 + 0.4 * ("full" in cell))
    if K is not None:
        for j, k in enumerate(K):
            ax.plot([j - 0.45, j + 0.45], [k, k], "k--", lw=1.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel("effective gain (force units)")
    ax.set_title("Local linearization of learned policies vs LQR K (dashed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "gains.png", dpi=150)
    plt.close(fig)


def fig_sample_efficiency(df):
    d = df[df.paradigm == "bc"].copy()
    d["n"] = d.apply(lambda r: r.n_data if pd.notna(r.n_data) else 70000, axis=1)
    cells = ["bc_pixel_cnn", "bc_pixel_direct", "bc_pixel_mlp"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cell in cells:
        dd = d[d.cell == cell].groupby("n")["return"].agg(["mean", "std"])
        ax.errorbar(dd.index, dd["mean"], yerr=dd["std"], marker="o", capsize=3, label=cell[3:])
    ax.set_xscale("log")
    ax.set_xlabel("expert transitions")
    ax.set_ylabel("return")
    ax.set_title("BC sample efficiency (pixel cells)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "sample_efficiency.png", dpi=150)
    plt.close(fig)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    df = load_summary()
    (ROOT / "report").mkdir(exist_ok=True)
    df.to_csv(ROOT / "report" / "summary.csv", index=False)
    print(df.groupby("cell")[["return", "length"]].mean().round(1))
    fig_grid_performance(df)
    fig_core_comparison(df)
    fig_convfree_rl_comparison(df)
    fig_learning_curves()
    fig_robustness()
    fig_tau()
    fig_saliency()
    fig_probes(df)
    fig_gains()
    fig_sample_efficiency(df)
    print(f"figures -> {FIG}")


if __name__ == "__main__":
    main()
