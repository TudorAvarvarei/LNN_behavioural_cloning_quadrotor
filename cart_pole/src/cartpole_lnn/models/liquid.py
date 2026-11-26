"""Liquid core (CfC / LTC, NCP-wired or fully connected) with tau extraction.

Everything runs step-by-step (not through ncps' sequence wrappers) so that RL
rollouts, BPTT training, and interpretability logging share one code path.

Tau semantics
-------------
- CfC ("default" mode) has no explicit tau; its per-neuron, input-dependent
  gate ``t_interp = sigmoid(time_a(x)*ts + time_b(x))`` plays the role of the
  time-constant system (Hasani et al. 2022). We record the gate g and report
  an effective time constant via the exponential-decay correspondence
  ``tau_eff = -ts / ln(1 - g + eps)`` (in units of env steps, ts = 1 step).
  This is a proxy; the LTC ablation validates it against a true tau.
- LTC has a real membrane time constant: ``tau_i = cm_i / (gleak_i + sum_j
  conductances_ij)``, input- and state-dependent. We recompute it from the
  same quantities the ODE solver uses.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfCCell, LTCCell
from ncps.torch.wired_cfc_cell import WiredCfCCell
from ncps.wirings import AutoNCP, FullyConnected

EPS = 1e-6


def _cfc_cell_step(cell: CfCCell, x_in: torch.Tensor, hx: torch.Tensor, ts: float):
    """Mirror of CfCCell.forward ("default" mode) that also returns the gate."""
    x = torch.cat([x_in, hx], 1)
    if cell.backbone_layers > 0:
        x = cell.backbone(x)
    if cell.sparsity_mask is not None:
        ff1 = F.linear(x, cell.ff1.weight * cell.sparsity_mask, cell.ff1.bias)
        ff2 = F.linear(x, cell.ff2.weight * cell.sparsity_mask, cell.ff2.bias)
    else:
        ff1 = cell.ff1(x)
        ff2 = cell.ff2(x)
    ff1 = cell.tanh(ff1)
    ff2 = cell.tanh(ff2)
    t_a = cell.time_a(x)
    t_b = cell.time_b(x)
    t_interp = cell.sigmoid(t_a * ts + t_b)
    new_hidden = ff1 * (1.0 - t_interp) + t_interp * ff2
    return new_hidden, t_interp


def _ltc_tau(cell: LTCCell, inputs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Membrane time constant tau = cm / (gleak + total synaptic conductance)."""
    fn = cell.make_positive_fn
    inputs = cell._map_inputs(inputs)
    sensory_w_activation = fn(cell._params["sensory_w"]) * cell._sigmoid(
        inputs, cell._params["sensory_mu"], cell._params["sensory_sigma"]
    )
    sensory_w_activation = sensory_w_activation * cell._params["sensory_sparsity_mask"]
    w_activation = fn(cell._params["w"]) * cell._sigmoid(
        state, cell._params["mu"], cell._params["sigma"]
    )
    w_activation = w_activation * cell._params["sparsity_mask"]
    g_total = (
        fn(cell._params["gleak"])
        + torch.sum(w_activation, dim=1)
        + torch.sum(sensory_w_activation, dim=1)
    )
    return fn(cell._params["cm"]) / (g_total + EPS)


class LiquidCore(nn.Module):
    """Uniform step interface over WiredCfC (NCP or FC wiring) and LTC.

    ``step`` returns (out, h_new, tau) where ``out`` is the cell's natural
    readout (motor neurons for NCP wiring) and ``tau`` per-neuron effective
    time constants in steps (None unless record_tau).
    """

    def __init__(
        self,
        input_dim: int,
        units: int = 24,
        motor_units: int = 4,
        cell_type: str = "cfc",  # "cfc" | "ltc"
        wiring_type: str = "ncp",  # "ncp" | "fc"
        seed: int = 22222,
    ):
        super().__init__()
        self.has_wiring = True
        self.has_timescales = True
        self.cell_type = cell_type
        self.wiring_type = wiring_type
        self.units = units
        if wiring_type == "ncp":
            self.wiring = AutoNCP(units, motor_units, seed=seed)
        elif wiring_type == "fc":
            self.wiring = FullyConnected(units, motor_units)
        else:
            raise ValueError(f"unknown wiring {wiring_type!r}")

        if cell_type == "cfc":
            self.cell = WiredCfCCell(input_dim, self.wiring)
            # concatenated-state index -> wiring neuron id, for analysis
            self.neuron_order = [
                n for l in range(self.wiring.num_layers) for n in self.wiring.get_neurons_of_layer(l)
            ]
            self.out_dim = len(self.wiring.get_neurons_of_layer(self.wiring.num_layers - 1))
        elif cell_type == "ltc":
            self.cell = LTCCell(self.wiring, in_features=input_dim)
            self.neuron_order = list(range(units))
            self.out_dim = self.wiring.output_dim
        else:
            raise ValueError(f"unknown cell {cell_type!r}")
        self.state_size = units

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.state_size, device=device)

    def step(self, x: torch.Tensor, h: torch.Tensor, ts: float = 1.0, record_tau: bool = False):
        if self.cell_type == "ltc":
            tau = _ltc_tau(self.cell, x, h) if record_tau else None
            out, h_new = self.cell(x, h, elapsed_time=ts)
            return out, h_new, tau

        # wired CfC: iterate layers, recording gates
        h_layers = torch.split(h, self.cell.layer_sizes, dim=1)
        new_h, gates = [], []
        inputs = x
        for i in range(self.cell.num_layers):
            layer = self.cell._layers[i]
            hi, gate = _cfc_cell_step(layer, inputs, h_layers[i], ts)
            inputs = hi
            new_h.append(hi)
            if record_tau:
                gates.append(gate)
        h_new = torch.cat(new_h, dim=1)
        tau = None
        if record_tau:
            g = torch.cat(gates, dim=1).clamp(EPS, 1 - EPS)
            tau = -ts / torch.log(1.0 - g)
        return inputs, h_new, tau
