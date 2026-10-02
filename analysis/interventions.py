"""Evaluation-only recurrent interventions shared by BC and RL analyses.

The functions in this module do not alter checkpoints.  They temporarily
replace the dense ncps cell equation while an evaluation is running and restore
the original method afterwards.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as functional


def _recurrent_cell(model: Any) -> torch.nn.Module:
    """Find the actor/controller ncps cell without depending on one frontend."""

    policy = getattr(model, "policy", None)
    if policy is not None:
        recurrent = getattr(policy, "lstm_actor", None)
        cell = getattr(recurrent, "rnn_cell", None)
        if cell is not None:
            return cell

    network = getattr(model, "model", model)
    visited: set[int] = set()
    while id(network) not in visited:
        visited.add(id(network))
        cell = getattr(network, "rnn_cell", None)
        if cell is not None:
            return cell
        nested = getattr(network, "rnn", None)
        if nested is None:
            break
        network = nested
    raise ValueError("The model has no supported dense ncps recurrent cell.")


def liquid_quantity_name(model: Any) -> str:
    """Return the intervention quantity, rejecting unsupported liquid cells."""

    cell = _recurrent_cell(model)
    name = type(cell).__name__
    if name == "CfCCell":
        if getattr(cell, "mode", None) == "pure":
            raise ValueError("Pure CfC has an exponential rate, not an interpolation gate; gate freezing is undefined.")
        return "cfc_gate"
    if name == "LTCCell":
        return "ltc_tau"
    if name == "WiredCfCCell":
        raise ValueError("Wired NCP-CfC has layer-local gates; one policy-level frozen gate is not well-defined.")
    raise ValueError(f"Unsupported recurrent cell for liquid freezing: {name}.")


def load_nominal_liquid_value(model: Any, result_dir: str | Path) -> tuple[str, np.ndarray]:
    """Load a per-neuron nominal gate/tau vector from a recorded rollout."""

    quantity = liquid_quantity_name(model)
    candidates = {
        "cfc_gate": ("internal_cfc_interpolation_gate", "cfc_gate"),
        "ltc_tau": ("internal_ltc_incoming_effective_time_constant", "ltc_tau"),
    }[quantity]
    path = Path(result_dir) / "steps.npz"
    if not path.exists():
        raise ValueError(f"Nominal result has no steps.npz: {path}")
    with np.load(path, allow_pickle=False) as data:
        key = next((candidate for candidate in candidates if candidate in data.files), None)
        if key is None:
            raise ValueError(
                f"Nominal result does not contain {quantity}; rerun it with internal recording enabled."
            )
        values = np.asarray(data[key], dtype=np.float64)
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError(f"Recorded {key} must have shape (steps, neurons).")
    nominal = np.nanmean(values, axis=0)
    if not np.all(np.isfinite(nominal)):
        raise ValueError(f"Recorded {key} has neurons without a finite nominal value.")
    if quantity == "ltc_tau" and np.any(nominal <= 0.0):
        raise ValueError("Nominal LTC effective time constants must be positive.")
    return quantity, nominal.astype(np.float32)


@contextmanager
def freeze_liquid_dynamics(model: Any, nominal_value: np.ndarray) -> Iterator[dict[str, Any]]:
    """Freeze a dense CfC gate or LTC total-conductance time constant.

    For LTC, the intervention fixes ``cm / total_conductance`` per neuron while
    leaving the instantaneous synaptic reversal-potential numerator dynamic.
    This isolates time-scale adaptation rather than freezing the whole cell.
    """

    cell = _recurrent_cell(model)
    quantity = liquid_quantity_name(model)
    nominal = np.asarray(nominal_value, dtype=np.float32).reshape(-1)
    state_size = int(getattr(cell, "hidden_size", getattr(cell, "state_size", nominal.size)))
    if nominal.size != state_size:
        raise ValueError(f"Frozen {quantity} has {nominal.size} values; cell state has {state_size}.")

    if quantity == "cfc_gate":
        original = cell.forward

        def frozen_forward(this, inputs, hx, ts):
            combined = torch.cat([inputs, hx], dim=1)
            if this.backbone_layers > 0:
                combined = this.backbone(combined)
            if this.sparsity_mask is not None:
                ff1 = functional.linear(combined, this.ff1.weight * this.sparsity_mask, this.ff1.bias)
                ff2 = functional.linear(combined, this.ff2.weight * this.sparsity_mask, this.ff2.bias)
            else:
                ff1 = this.ff1(combined)
                ff2 = this.ff2(combined)
            ff1 = this.tanh(ff1)
            ff2 = this.tanh(ff2)
            gate = torch.as_tensor(nominal, dtype=ff1.dtype, device=ff1.device).reshape(1, -1)
            if this.mode == "no_gate":
                next_hidden = ff1 + gate * ff2
            else:
                next_hidden = ff1 * (1.0 - gate) + gate * ff2
            return next_hidden, next_hidden

        cell.forward = MethodType(frozen_forward, cell)
        try:
            yield {"quantity": quantity, "values": nominal}
        finally:
            cell.forward = original
        return

    original_solver = cell._ode_solver

    def frozen_ode_solver(this, inputs, state, elapsed_time):
        v_pre = state
        sensory = this.make_positive_fn(this._params["sensory_w"]) * this._sigmoid(
            inputs, this._params["sensory_mu"], this._params["sensory_sigma"]
        )
        sensory = sensory * this._params["sensory_sparsity_mask"]
        sensory_numerator = torch.sum(sensory * this._params["sensory_erev"], dim=1)
        cm = this.make_positive_fn(this._params["cm"])
        cm_t = cm / (elapsed_time / this._ode_unfolds)
        fixed_tau = torch.as_tensor(nominal, dtype=state.dtype, device=state.device).reshape(1, -1)
        fixed_conductance = cm / fixed_tau
        recurrent_weights = this.make_positive_fn(this._params["w"])
        gleak = this.make_positive_fn(this._params["gleak"])
        for _ in range(this._ode_unfolds):
            recurrent = recurrent_weights * this._sigmoid(v_pre, this._params["mu"], this._params["sigma"])
            recurrent = recurrent * this._params["sparsity_mask"]
            synaptic_numerator = torch.sum(recurrent * this._params["erev"], dim=1) + sensory_numerator
            numerator = cm_t * v_pre + gleak * this._params["vleak"] + synaptic_numerator
            v_pre = numerator / (cm_t + fixed_conductance + this._epsilon)
        return v_pre

    cell._ode_solver = MethodType(frozen_ode_solver, cell)
    try:
        yield {"quantity": quantity, "values": nominal}
    finally:
        cell._ode_solver = original_solver


def paired_hidden_drift(
    nominal_steps: dict[str, np.ndarray],
    perturbed_steps: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return hidden displacement on the exact shared (episode, step) support."""

    def fields(steps: dict[str, np.ndarray]):
        hidden_key = "hidden" if "hidden" in steps else "hidden_state"
        time_key = "time" if "time" in steps else "time_s"
        if hidden_key not in steps or np.asarray(steps[hidden_key]).shape[1] == 0:
            raise ValueError("Both results must contain recorded recurrent state.")
        return hidden_key, time_key

    nominal_hidden_key, nominal_time_key = fields(nominal_steps)
    perturbed_hidden_key, perturbed_time_key = fields(perturbed_steps)
    nominal_lookup = {
        (int(episode), int(step)): index
        for index, (episode, step) in enumerate(zip(nominal_steps["episode_id"], nominal_steps["step"]))
    }
    pairs = []
    for perturbed_index, key in enumerate(zip(perturbed_steps["episode_id"], perturbed_steps["step"])):
        nominal_index = nominal_lookup.get((int(key[0]), int(key[1])))
        if nominal_index is not None:
            pairs.append((nominal_index, perturbed_index))
    if not pairs:
        raise ValueError("Results have no shared (episode_id, step) samples.")
    nominal_indices = np.asarray([item[0] for item in pairs], dtype=int)
    perturbed_indices = np.asarray([item[1] for item in pairs], dtype=int)
    nominal_hidden = np.asarray(nominal_steps[nominal_hidden_key], dtype=np.float64)[nominal_indices]
    perturbed_hidden = np.asarray(perturbed_steps[perturbed_hidden_key], dtype=np.float64)[perturbed_indices]
    if nominal_hidden.shape[1] != perturbed_hidden.shape[1]:
        raise ValueError("Hidden dimensions differ between nominal and perturbed results.")
    return {
        "episode_id": np.asarray(nominal_steps["episode_id"])[nominal_indices],
        "step": np.asarray(nominal_steps["step"])[nominal_indices],
        "time": np.asarray(nominal_steps[nominal_time_key], dtype=np.float64)[nominal_indices],
        "hidden_drift": np.linalg.norm(perturbed_hidden - nominal_hidden, axis=1),
    }
