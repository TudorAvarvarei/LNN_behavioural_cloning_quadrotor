"""NCP wiring structure and per-neuron sensitivity.

Plots the sensory->inter->command->motor graph from the wiring adjacency
matrices and computes gradient-based sensitivity of each liquid neuron to
each true state variable (via the observation), tying structure to function.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

STATE_NAMES = ["x", "x_dot", "theta", "theta_dot"]


def neuron_state_sensitivity(policy, device, obs_batch: np.ndarray, h_batch: np.ndarray | None = None) -> np.ndarray:
    """(n_neurons, obs_dim) mean |d h_i / d obs_j| over a batch.

    Only meaningful for vector observations, where obs dims are state vars.
    For pixel policies use the linear probe on hidden units instead.
    """
    policy = policy.to(device).eval()
    obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=device).requires_grad_(True)
    B = obs.shape[0]
    h0 = (
        policy.initial_state(B, device)
        if h_batch is None
        else torch.as_tensor(h_batch, dtype=torch.float32, device=device)
    )
    res = policy.step(obs, h0)
    hn = res["h"]
    sens = np.zeros((hn.shape[1], obs.shape[1]), dtype=np.float64)
    for i in range(hn.shape[1]):
        grad = torch.autograd.grad(hn[:, i].sum(), obs, retain_graph=(i < hn.shape[1] - 1))[0]
        sens[i] = grad.abs().mean(dim=0).cpu().numpy()
    return sens


def hidden_probe_sensitivity(hiddens: np.ndarray, states: np.ndarray) -> np.ndarray:
    """(n_neurons, 4) |correlation| of each hidden unit with each state var —
    the pixel-condition substitute for input-gradient sensitivity."""
    h = hiddens - hiddens.mean(0)
    s = states - states.mean(0)
    h_std = h.std(0) + 1e-9
    s_std = s.std(0) + 1e-9
    corr = (h.T @ s) / len(h) / np.outer(h_std, s_std)
    return np.abs(corr)


def plot_wiring(core, sensitivity: np.ndarray | None = None, path: str | None = None, sensory_names: list[str] | None = None):
    """Layered layout: sensory | inter | command | motor. Edge sign from
    adjacency polarity; node color = dominant state variable (sensitivity)."""
    wiring = core.wiring
    n_layers = wiring.num_layers
    layers = [list(range(-wiring.input_dim, 0))] + [wiring.get_neurons_of_layer(l) for l in range(n_layers)]
    labels = ["sensory"] + (["inter", "command", "motor"] if n_layers == 3 else [f"layer{l}" for l in range(n_layers)])

    pos = {}
    for li, neurons in enumerate(layers):
        ys = np.linspace(0, 1, len(neurons) + 2)[1:-1]
        for k, nid in enumerate(neurons):
            pos[nid] = (li, ys[k])

    fig, ax = plt.subplots(figsize=(9, 6))
    # sensory synapses
    sam = wiring.sensory_adjacency_matrix
    for i in range(sam.shape[0]):
        for j in range(sam.shape[1]):
            if sam[i, j] != 0 and (-wiring.input_dim + i) in pos and j in pos:
                x0, y0 = pos[-wiring.input_dim + i]
                x1, y1 = pos[j]
                ax.plot([x0, x1], [y0, y1], color=("tab:blue" if sam[i, j] > 0 else "tab:red"), alpha=0.25, lw=0.7, zorder=1)
    # internal synapses
    am = wiring.adjacency_matrix
    for i in range(am.shape[0]):
        for j in range(am.shape[1]):
            if am[i, j] != 0 and i in pos and j in pos:
                x0, y0 = pos[i]
                x1, y1 = pos[j]
                ax.plot([x0, x1], [y0, y1], color=("tab:blue" if am[i, j] > 0 else "tab:red"), alpha=0.35, lw=0.8, zorder=1)

    cmap = plt.get_cmap("viridis")
    # sensitivity rows are hidden-state positions; map wiring id -> position
    state_pos = {nid: p for p, nid in enumerate(core.neuron_order)}
    for li, neurons in enumerate(layers):
        for k, nid in enumerate(neurons):
            x, y = pos[nid]
            color = "lightgray"
            if li == 0:
                color = "wheat"
            elif sensitivity is not None and nid in state_pos:
                dom = int(np.argmax(sensitivity[state_pos[nid]]))
                color = cmap(dom / max(sensitivity.shape[1] - 1, 1))
            ax.scatter([x], [y], s=220, c=[color], edgecolors="k", zorder=2)
            name = (
                sensory_names[k] if li == 0 and sensory_names and len(sensory_names) == len(neurons) else str(nid)
            )
            ax.text(x, y, name, ha="center", va="center", fontsize=7, zorder=3)
    for li, lab in enumerate(labels):
        ax.text(li, 1.03, lab, ha="center", fontsize=10)
    ax.axis("off")
    if sensitivity is not None:
        import matplotlib.patches as mpatches

        handles = [mpatches.Patch(color=cmap(j / 3), label=STATE_NAMES[j]) for j in range(min(4, sensitivity.shape[1]))]
        ax.legend(handles=handles, title="dominant sensitivity", loc="lower right", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
