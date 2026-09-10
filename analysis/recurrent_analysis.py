"""Optional recurrent-state and mathematically grounded LNN internals."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch

from .models import find_recurrent_core, hidden_components


def _frontend_output(model: torch.nn.Module, model_input: torch.Tensor) -> tuple[torch.nn.Module, torch.Tensor]:
    network = getattr(model, "model", model)
    core = find_recurrent_core(model)
    if hasattr(network, "conv_block"):
        batch, sequence = model_input.shape[:2]
        flattened = model_input.reshape(batch * sequence, *model_input.shape[2:])
        features = network.conv_block(flattened)
        return core, features.reshape(batch, sequence, -1)
    if hasattr(network, "mlp_block"):
        return core, network.mlp_block(model_input)
    return core, model_input


def extract_temporal_quantities(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    incoming_hidden: Any,
    timespan: torch.Tensor | None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Extract only quantities justified by the installed ncps equations.

    CfC default/no-gate exposes its exact interpolation gate.  Pure CfC exposes
    the exact exponential decay rate and reciprocal time scale.  LTC exposes
    the incoming-state membrane time constant ``cm / total_conductance``;
    conductance changes during ODE unfolds, so this is explicitly not described
    as a constant parameter.  Wired CfC/NCP is left unsupported because its
    layered cell routing is not equivalent to the dense-cell formula.
    """
    if incoming_hidden is None:
        return {}, {"status": "unavailable_on_first_step_without_initialized_hidden"}
    with torch.no_grad():
        core, features = _frontend_output(model, model_input)
        class_name = type(core).__name__.lower()
        if features.ndim != 3 or features.shape[1] != 1:
            return {}, {"status": "unsupported_non_single_step_controller_call"}
        inputs = features[:, 0]
        components = hidden_components(incoming_hidden)
        hidden = components[0]
        if getattr(core, "use_mixed", False):
            if len(components) < 2:
                return {}, {"status": "mixed_memory_state_missing_cell_component"}
            hidden, _ = core.lstm(inputs, (components[0], components[1]))
        ts = torch.tensor(1.0, device=inputs.device) if timespan is None else timespan.reshape(-1)

        if class_name == "cfc":
            if getattr(core, "wired_mode", False) or type(getattr(core, "rnn_cell", None)).__name__ != "CfCCell":
                return {}, {"status": "unsupported_wired_cfc_dynamic_gate; hidden/group activity remains available"}
            cell = core.rnn_cell
            backbone_value = torch.cat([inputs, hidden], dim=1)
            if cell.backbone_layers > 0:
                backbone_value = cell.backbone(backbone_value)
            ff1 = cell.ff1(backbone_value)
            if cell.mode == "pure":
                rate = torch.abs(cell.w_tau) + torch.abs(ff1)
                tau = torch.reciprocal(rate + 1e-12)
                return {
                    "cfc_decay_rate": rate.squeeze(0).cpu().numpy(),
                    "cfc_effective_time_constant": tau.squeeze(0).cpu().numpy(),
                }, {
                    "cfc_effective_time_constant": "1 / (abs(w_tau) + abs(ff1(x,h))); exact reciprocal rate in the installed pure-CfC exponential",
                }
            gate = torch.sigmoid(cell.time_a(backbone_value) * ts.reshape(-1, 1) + cell.time_b(backbone_value))
            return {"cfc_interpolation_gate": gate.squeeze(0).cpu().numpy()}, {
                "cfc_interpolation_gate": "sigmoid(time_a(x,h) * timespan + time_b(x,h)); exact installed CfC gate, not relabeled as a time constant",
            }

        if class_name == "ltc":
            cell = core.rnn_cell
            mapped_inputs = cell._map_inputs(inputs)
            sensory = cell.make_positive_fn(cell._params["sensory_w"]) * cell._sigmoid(
                mapped_inputs, cell._params["sensory_mu"], cell._params["sensory_sigma"]
            )
            sensory = sensory * cell._params["sensory_sparsity_mask"]
            recurrent = cell.make_positive_fn(cell._params["w"]) * cell._sigmoid(
                hidden, cell._params["mu"], cell._params["sigma"]
            )
            recurrent = recurrent * cell._params["sparsity_mask"]
            conductance = (
                cell.make_positive_fn(cell._params["gleak"])
                + torch.sum(sensory, dim=1)
                + torch.sum(recurrent, dim=1)
            )
            tau = cell.make_positive_fn(cell._params["cm"]) / (conductance + cell._epsilon)
            return {"ltc_incoming_effective_time_constant": tau.squeeze(0).cpu().numpy()}, {
                "ltc_incoming_effective_time_constant": "cm / (gleak + sensory_conductance + recurrent_conductance), evaluated at the incoming state before ODE unfolds",
            }
    return {}, {"status": f"unsupported_recurrent_core_{type(core).__name__}"}


def hidden_state_summary(hidden: np.ndarray, extreme_threshold: float = 10.0) -> dict[str, Any]:
    hidden = np.asarray(hidden, dtype=np.float64)
    if hidden.ndim != 2 or hidden.shape[1] == 0:
        raise ValueError("hidden must have shape (steps, hidden_features) with at least one feature.")
    return {
        "samples": int(hidden.shape[0]),
        "features": int(hidden.shape[1]),
        "per_neuron_mean": np.mean(hidden, axis=0),
        "per_neuron_std": np.std(hidden, axis=0),
        "per_neuron_min": np.min(hidden, axis=0),
        "per_neuron_max": np.max(hidden, axis=0),
        "hidden_norm_mean": float(np.linalg.norm(hidden, axis=1).mean()),
        "hidden_norm_max": float(np.linalg.norm(hidden, axis=1).max()),
        "extreme_threshold": float(extreme_threshold),
        "extreme_value_fraction": float(np.mean(np.abs(hidden) >= extreme_threshold)),
    }


def activity_by_phase(hidden: np.ndarray, phase_codes: np.ndarray) -> dict[str, Any]:
    hidden = np.asarray(hidden, dtype=np.float64)
    phase_codes = np.asarray(phase_codes).reshape(-1)
    if len(hidden) != len(phase_codes):
        raise ValueError("hidden and phase_codes lengths differ.")
    names = {0: "recovery", 1: "approach", 2: "hover"}
    result: dict[str, Any] = {}
    for code, name in names.items():
        selected = hidden[phase_codes == code]
        if selected.size:
            result[name] = {
                "samples": int(len(selected)),
                "mean": np.mean(selected, axis=0),
                "std": np.std(selected, axis=0),
                "norm_mean": float(np.linalg.norm(selected, axis=1).mean()),
            }
    return result


def event_aligned_windows(
    values: np.ndarray,
    episode_ids: np.ndarray,
    times: np.ndarray,
    event_codes: np.ndarray,
    event_bit: int,
    window: tuple[float, float] = (-0.5, 1.0),
) -> list[dict[str, np.ndarray]]:
    values = np.asarray(values)
    episode_ids = np.asarray(episode_ids)
    times = np.asarray(times, dtype=np.float64)
    event_codes = np.asarray(event_codes, dtype=np.int64)
    results = []
    for episode in np.unique(episode_ids):
        selection = np.flatnonzero((episode_ids == episode) & ((event_codes & event_bit) != 0))
        if not selection.size:
            continue
        event_index = int(selection[0])
        relative = times - times[event_index]
        keep = (episode_ids == episode) & (relative >= window[0]) & (relative <= window[1])
        results.append({
            "episode_id": np.asarray([episode]),
            "relative_time": relative[keep],
            "values": values[keep],
        })
    return results


def ncp_group_activity(hidden: np.ndarray, wiring_metadata: dict[str, Any]) -> dict[str, Any]:
    hidden = np.asarray(hidden, dtype=np.float64)
    result = {}
    for group in ("inter", "command", "motor"):
        indices = wiring_metadata.get(f"{group}_neurons")
        if indices:
            selected = hidden[:, np.asarray(indices, dtype=int)]
            result[group] = {
                "neurons": len(indices),
                "mean_abs_activity": float(np.mean(np.abs(selected))),
                "rms_activity": float(np.sqrt(np.mean(np.square(selected)))),
            }
    return result
