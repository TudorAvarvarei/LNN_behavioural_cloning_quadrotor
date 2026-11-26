"""Evaluation-only interventions on trained cores; no weights are changed."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def initial_state(policy, batch, device):
    state = policy.initial_state(batch, device)
    # An LSTM carries both hidden and cell states. This adapter also supports
    # the initial tensor returned by the current common _DenseCore interface.
    if (policy.core.cell_type == "lstm" and isinstance(state, torch.Tensor)
            and not getattr(policy.core, "packed_state", False)):
        state = (state, torch.zeros_like(state))
    return state


def zero_state(state):
    if isinstance(state, tuple):
        return tuple(zero_state(value) for value in state)
    return torch.zeros_like(state)


def cfc_step(core, inputs, state, ts=1., frozen=None):
    parts = torch.split(state, core.cell.layer_sizes, dim=1)
    new_states, gates = [], []
    offset = 0
    for index, part in enumerate(parts):
        cell = core.cell._layers[index]
        combined = torch.cat([inputs, part], dim=1)
        if cell.backbone_layers > 0:
            combined = cell.backbone(combined)
        if cell.sparsity_mask is None:
            first, second = cell.ff1(combined), cell.ff2(combined)
        else:
            first = F.linear(combined, cell.ff1.weight * cell.sparsity_mask, cell.ff1.bias)
            second = F.linear(combined, cell.ff2.weight * cell.sparsity_mask, cell.ff2.bias)
        first, second = cell.tanh(first), cell.tanh(second)
        size = part.shape[1]
        gate = (cell.sigmoid(cell.time_a(combined) * ts + cell.time_b(combined))
                if frozen is None else frozen[:, offset:offset + size].expand(len(inputs), -1))
        inputs = first * (1 - gate) + second * gate
        new_states.append(inputs)
        gates.append(gate)
        offset += size
    return inputs, torch.cat(new_states, dim=1), torch.cat(gates, dim=1)


def ltc_step(core, inputs, state, ts=1., frozen=None, instantaneous_reference=False):
    """Clamp tau, retaining the instantaneous equilibrium drive I/(G+epsilon).

    Native substep: h' = (cm/dt*h + I)/(cm/dt + G + epsilon).
    Frozen tau:    h' = (tau_ref/dt*h + I/(G+epsilon))/(tau_ref/dt + 1).
    The latter is equivalent to setting cm_eff=tau_ref*(G+epsilon). It isolates
    the relaxation rate, unlike replacing G alone, which also changes the drive.
    """
    cell = core.cell
    positive = cell.make_positive_fn
    p = cell._params
    mapped = cell._map_inputs(inputs)
    sensory = positive(p["sensory_w"]) * cell._sigmoid(mapped, p["sensory_mu"], p["sensory_sigma"])
    sensory = sensory * p["sensory_sparsity_mask"]
    sensory_current = torch.sum(sensory * p["sensory_erev"], dim=1)
    sensory_conductance = torch.sum(sensory, dim=1)
    cm = positive(p["cm"])
    gleak = positive(p["gleak"])
    step = ts / cell._ode_unfolds
    cm_t = cm / step
    weights = positive(p["w"])
    recorded = None
    for _ in range(cell._ode_unfolds):
        conductance = weights * cell._sigmoid(state, p["mu"], p["sigma"])
        conductance = conductance * p["sparsity_mask"]
        current = torch.sum(conductance * p["erev"], dim=1) + sensory_current
        synaptic_total = torch.sum(conductance, dim=1) + sensory_conductance
        total = gleak + synaptic_total
        drive_current = gleak * p["vleak"] + current
        native_tau = cm / (total + cell._epsilon)
        used_tau = native_tau if frozen is None else frozen.expand(len(inputs), -1)
        if recorded is None:
            recorded = used_tau
        if frozen is None and not instantaneous_reference:
            # Preserve the operation order of ncps' original solver exactly.
            numerator = cm_t * state + gleak * p["vleak"] + current
            state = numerator / (cm_t + gleak + synaptic_total + cell._epsilon)
        else:
            ratio = used_tau / step
            drive = drive_current / (total + cell._epsilon)
            state = (ratio * state + drive) / (ratio + 1)
    return cell._map_outputs(state), state, recorded


class MechanismController:
    def __init__(self, policy, batch_size, ts, *, reset_steps=0, frozen=None, record=False):
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device
        self.hidden = initial_state(policy, batch_size, self.device)
        self.ts, self.reset_steps, self.tick = ts, reset_steps, 0
        self.frozen = (torch.as_tensor(frozen, dtype=torch.float32, device=self.device).reshape(1, -1)
                       if frozen is not None else None)
        self.record = record
        self.quantity_trace = []

    @torch.inference_mode()
    def act(self, observations):
        if self.reset_steps and self.tick > 0 and self.tick % self.reset_steps == 0:
            self.hidden = zero_state(self.hidden)
        self.tick += 1
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        features = self.policy.frontend(obs)
        core = self.policy.core
        if core.cell_type == "cfc":
            output, self.hidden, quantity = cfc_step(core, features, self.hidden, self.ts, self.frozen)
        elif core.cell_type == "ltc":
            output, self.hidden, quantity = ltc_step(core, features, self.hidden, self.ts, self.frozen)
        else:
            output, self.hidden, quantity = core.step(features, self.hidden, ts=self.ts, record_tau=True)
        if self.record and quantity is not None:
            self.quantity_trace.append(quantity.cpu().numpy().copy())
        return self.policy.actor(output).squeeze(-1).clamp(-1, 1).cpu().numpy()


def quantity_to_tau(quantity, kind, ts=1.):
    if kind == "cfc":
        gate = np.clip(quantity, 1e-6, 1 - 1e-6)
        return -ts / np.log1p(-gate)
    return quantity
